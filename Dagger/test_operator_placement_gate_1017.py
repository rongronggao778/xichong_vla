"""Offline task/epoch/release/placement evidence tests; no robot or MQTT access."""

import ast
import copy
from pathlib import Path
import queue
import sys
import types
import unittest

TOOLS = Path(__file__).parent / "runtime/agibot/tools"
sys.path.insert(0, str(TOOLS))
from g2_operator_placement_gate import (
    OperatorConfirmationRejected, OperatorPlacementGate, discard_release_prediction,
    validate_placement_verification, validate_operator_execution_profile,
)
from test_submit_latency_1017 import Fixture


IDENTITY = dict(schema=1, model_path="/home/huang/grr/g2_datasets/xichong_1017/checkpoint-5000",
                checkpoint_fingerprint="a" * 64)
POSE = [.7, -.17, 1.05, 0., 0., 0., 1.]


class OperatorPlacementTests(unittest.TestCase):
    def gate(self):
        return OperatorPlacementGate("task-new", IDENTITY, translation_m=.0005)

    def decide(self, gate, stage="release", held=0., stamp=100):
        request = gate.begin(stage, POSE, held, stamp)
        reply = gate.decide(dict(request, decision="confirm"))
        self.assertTrue(reply["accepted"])
        self.assertEqual(reply["acknowledgement"], "no_motion")
        return gate.consume(POSE, held, stamp + 1)

    def released(self):
        gate = self.gate()
        self.decide(gate)
        self.assertTrue(gate.release_is_authorized(POSE, 0., 102))
        gate.note_release_executed(-.04)
        gate.note_release_executed(-.785)
        return gate

    def completed(self):
        gate = self.released()
        self.decide(gate, "placement", -.785, 200)
        return gate

    def test_two_independent_confirmations_make_verified_proof(self):
        proof = self.completed().completion_proof()
        self.assertEqual(proof, validate_placement_verification(proof, "task-new", IDENTITY))
        self.assertNotEqual(proof["release_confirmation"]["confirmation_id"],
                            proof["placement_confirmation"]["confirmation_id"])

    def test_execution_profile_cannot_cross_release_and_withdrawal_in_one_chunk(self):
        valid = dict(full_h16=False, reobserve_each_release_action=True,
                     reobserve_before_predicted_release=True)
        validate_operator_execution_profile(valid)
        for mutation in (dict(full_h16=True), dict(reobserve_each_release_action=False),
                         dict(reobserve_before_predicted_release=False),
                         dict(reobserve_each_release_action=None),
                         dict(reobserve_before_predicted_release=1)):
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, "H4x2"):
                validate_operator_execution_profile(dict(valid, **mutation))

    def test_no_confirmation_cannot_complete(self):
        with self.assertRaises(ValueError):
            self.gate().completion_proof()

    def test_release_only_cannot_complete(self):
        with self.assertRaisesRegex(ValueError, "missing independent placement"):
            self.released().completion_proof()

    def test_placement_cannot_be_confirmed_before_fully_open(self):
        gate = self.gate()
        self.decide(gate)
        gate.release_is_authorized(POSE, 0., 102)
        gate.note_release_executed(-.3)
        with self.assertRaisesRegex(ValueError, "fully-open"):
            gate.begin("placement", POSE, -.3, 200)

    def test_operator_confirm_never_authorizes_original_prediction(self):
        gate = self.gate()
        self.decide(gate)
        for stamp in (99, 100, 101):
            with self.subTest(stamp=stamp), self.assertRaisesRegex(ValueError, "fresh observation"):
                gate.release_is_authorized(POSE, 0., stamp)
        self.assertTrue(gate.release_is_authorized(POSE, 0., 102))

    def test_anchor_translation_invalidates_release(self):
        gate = self.gate()
        self.decide(gate)
        moved = list(POSE); moved[0] += .0006
        self.assertFalse(gate.release_is_authorized(moved, 0., 102))
        self.assertNotIn("release", gate.confirmations)

    def test_anchor_rotation_invalidates_release(self):
        gate = self.gate()
        self.decide(gate)
        moved = list(POSE); moved[5], moved[6] = .001, .9999995
        self.assertFalse(gate.release_is_authorized(moved, 0., 102))

    def test_gripper_change_invalidates_release(self):
        gate = self.gate(); self.decide(gate)
        self.assertFalse(gate.release_is_authorized(POSE, -.02, 102))

    def test_closed_motion_invalidates_release_when_anchor_moves(self):
        gate = self.gate(); self.decide(gate)
        moved = list(POSE); moved[0] += .0006
        gate.note_closed_motion(moved, 0.)
        self.assertFalse(gate.release_is_authorized(moved, 0., 102))

    def test_small_open_then_closed_requires_another_confirmation(self):
        gate = self.gate(); self.decide(gate)
        gate.release_is_authorized(POSE, 0., 102)
        gate.note_release_executed(-.0351)
        gate.note_release_executed(-.0046)
        self.assertIsNone(gate.release_execution_ns)
        self.assertFalse(gate.release_is_authorized(POSE, -.0046, 103))

    def test_open_feedback_without_authorization_fails(self):
        with self.assertRaisesRegex(RuntimeError, "lacks operator"):
            self.gate().note_release_executed(-.04)

    def test_identity_mismatches_are_rejected_without_consuming_nonce(self):
        for field, value in (("confirmation_id", "b"*32), ("task_id", "task-old"),
                             ("stage", "placement"), ("executor_epoch", "c"*32),
                             ("checkpoint_identity", dict(IDENTITY, checkpoint_fingerprint="b"*64))):
            with self.subTest(field=field):
                gate = self.gate(); request = gate.begin("release", POSE, 0., 100)
                with self.assertRaisesRegex(ValueError, "identity mismatch"):
                    gate.decide(dict(request, **{field: value}, decision="confirm"))
                self.assertNotIn("decision", gate.pending)

    def test_one_use_nonce_rejects_double_decision(self):
        gate = self.gate(); request = gate.begin("release", POSE, 0., 100)
        gate.decide(dict(request, decision="confirm"))
        with self.assertRaisesRegex(ValueError, "consumed"):
            gate.decide(dict(request, decision="confirm"))
        gate.consume(POSE, 0., 101)
        with self.assertRaisesRegex(ValueError, "consumed"):
            gate.decide(dict(request, decision="confirm"))

    def test_reject_and_cancel_end_without_release_authorization(self):
        for decision in ("reject", "cancel"):
            with self.subTest(decision=decision):
                gate = self.gate(); request = gate.begin("release", POSE, 0., 100)
                reply = gate.decide(dict(request, decision=decision))
                self.assertEqual(reply["status"], "OPERATOR_REJECTED")
                with self.assertRaises(OperatorConfirmationRejected):
                    gate.consume(POSE, 0., 101)
                self.assertFalse(gate.release_is_authorized(POSE, 0., 102))

    def test_waiting_anchor_change_rejects_confirmation(self):
        gate = self.gate(); request = gate.begin("release", POSE, 0., 100)
        gate.decide(dict(request, decision="confirm"))
        moved = list(POSE); moved[2] += .001
        with self.assertRaisesRegex(RuntimeError, "anchor changed"):
            gate.consume(moved, 0., 101)

    def test_confirmation_requires_new_feedback(self):
        gate = self.gate(); request = gate.begin("release", POSE, 0., 100)
        gate.decide(dict(request, decision="confirm"))
        with self.assertRaises(RuntimeError):
            gate.consume(POSE, 0., 100)

    def test_missing_task_or_checkpoint_blocks(self):
        for task, identity in ((None, IDENTITY), ("", IDENTITY), ("task-new", None),
                               ("task-new", dict(IDENTITY, schema=True))):
            with self.subTest(task=task, identity=identity), self.assertRaises(ValueError):
                OperatorPlacementGate(task, identity, translation_m=.0005)

    def test_nan_gripper_never_authorizes(self):
        gate = self.gate(); self.decide(gate)
        with self.assertRaises(ValueError):
            gate.release_is_authorized(POSE, float("nan"), 102)

    def test_cross_task_checkpoint_or_executor_proofs_fail(self):
        for field, value in (("task_id", "task-old"), ("executor_epoch", "b"*32),
                             ("checkpoint_identity", dict(IDENTITY, checkpoint_fingerprint="b"*64))):
            proof = self.completed().completion_proof(); proof[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_placement_verification(proof, "task-new", IDENTITY)

    def test_no_boolean_or_model_prediction_can_replace_operator_evidence(self):
        for mutation in ({"verified": False}, {"verified": 1}, {"source": "model"},
                         {"placement_confirmation": True}, {"release_confirmation": None}):
            proof = self.completed().completion_proof(); proof.update(mutation)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_placement_verification(proof, "task-new", IDENTITY)

    def test_nonce_reuse_and_pre_release_confirmation_fail(self):
        proof = self.completed().completion_proof()
        proof["placement_confirmation"]["confirmation_id"] = proof["release_confirmation"]["confirmation_id"]
        with self.assertRaisesRegex(ValueError, "independent"):
            validate_placement_verification(proof, "task-new", IDENTITY)
        proof = self.completed().completion_proof()
        proof["fully_open_monotonic_ns"] = proof["placement_confirmation"]["confirmed_monotonic_ns"] + 1
        with self.assertRaisesRegex(ValueError, "follow verified release"):
            validate_placement_verification(proof, "task-new", IDENTITY)

    def test_nested_stage_identity_and_timestamp_tamper_fails(self):
        changes = (("task_id", "old"), ("stage", "release"), ("decision", "reject"),
                   ("confirmed_monotonic_ns", True), ("requested_feedback_ns", 999999))
        for key, value in changes:
            proof = self.completed().completion_proof()
            proof["placement_confirmation"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_placement_verification(proof, "task-new", IDENTITY)

    def test_validator_returns_independent_copy(self):
        proof = self.completed().completion_proof()
        returned = validate_placement_verification(proof, "task-new", IDENTITY)
        returned["placement_confirmation"]["task_id"] = "changed"
        self.assertEqual(proof["placement_confirmation"]["task_id"], "task-new")


class ExecutorIntegrationTests(unittest.TestCase):
    path = Path(__file__).parent / "runtime/agibot/robot/g2_groot_continuous.py"

    def test_compact_info_omits_large_references_before_serialization(self):
        tree = ast.parse(self.path.read_text())
        chosen = [node for node in tree.body
                  if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "COMPACT_PROFILE_KEYS" for t in node.targets))
                  or (isinstance(node, ast.FunctionDef) and node.name == "executor_info")]
        namespace = {}; exec(compile(ast.Module(body=chosen, type_ignores=[]), str(self.path), "exec"), namespace)
        refs = [list(range(100))] * 10000
        state = dict(profile=dict(execution_strategy="strict_fresh", placement_references=refs,
                                  operator_placement_confirmation=True), ready=False,
                     operator_confirmation=dict(stage="release", confirmation_id="abc"))
        compact = namespace["executor_info"](state, compact=True)
        self.assertNotIn("placement_references", compact["profile"])
        self.assertEqual(compact["operator_confirmation"], state["operator_confirmation"])
        self.assertIs(namespace["executor_info"](state)["profile"]["placement_references"], refs)

    def test_release_plan_discard_and_post_release_gate_precede_next_window(self):
        source = self.path.read_text()
        release = source.index('wait_operator_confirmation("release", anchor)')
        sender = source.index('send_queue.put_nowait(str(job))', release)
        self.assertIn('discard_release_prediction(progress, state, report, workflow)', source[:release])
        self.assertIn('continue', source[release:sender])
        placement = source.index('wait_operator_confirmation("placement", idle_anchor)')
        ready = source.index('last_receipt=receipt', placement)
        self.assertLess(placement, ready)
        self.assertIn('report["placement_verification"] = operator_gate.completion_proof()', source)

    def arm_gate(self):
        tree = ast.parse(self.path.read_text())
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "wait_for_session_arm"]
        namespace = dict(queue=queue)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(self.path), "exec"), namespace)
        return namespace["wait_for_session_arm"]

    def test_passive_shadow_never_waits_for_arm_or_touches_execution_helpers(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("shadow touched the execution arm gate")
        requests = types.SimpleNamespace(get_nowait=forbidden)
        stop = types.SimpleNamespace(wait=forbidden)
        self.assertIs(self.arm_gate()(False, requests, forbidden, stop), False)

    def test_execute_waits_for_explicit_arm_and_keeps_ticking(self):
        events = []
        requests = queue.Queue()
        calls = 0
        def tick():
            nonlocal calls
            calls += 1
            events.append("tick")
            if calls == 2:
                requests.put(dict(op="arm_session"))
        stop = types.SimpleNamespace(wait=lambda seconds: events.append("wait"))
        self.assertIs(self.arm_gate()(True, requests, tick, stop), True)
        self.assertEqual(events, ["tick", "wait", "tick"])

    def test_execute_cannot_accept_a_motion_request_as_arm(self):
        requests = queue.Queue(); requests.put(dict(op="submit_window"))
        with self.assertRaisesRegex(RuntimeError, "before executor arm"):
            self.arm_gate()(True, requests, lambda: None, types.SimpleNamespace(wait=lambda _: None))

    def test_sender_watchdog_and_stop_channel_creation_remain_execute_only(self):
        tree = ast.parse(self.path.read_text())
        parents = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        creations = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id == "MonitorStopChannel":
                creations.append(node)
            if (isinstance(node.func, ast.Attribute) and node.func.attr == "Process"
                    and any(keyword.arg == "target" and isinstance(keyword.value, ast.Name)
                            and keyword.value.id in ("sender", "watchdog") for keyword in node.keywords)):
                creations.append(node)
        self.assertEqual(len(creations), 3)
        for node in creations:
            ancestors = []
            while node in parents:
                node = parents[node]; ancestors.append(node)
            self.assertTrue(any(isinstance(parent, ast.If)
                                and ast.unparse(parent.test) == "args.execute" for parent in ancestors))


def actual_progress():
    """Load the production accounting class without optional NumPy/SciPy imports."""
    path = TOOLS / "g2_continuous_contract.py"
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body
             if (isinstance(node, ast.ClassDef) and node.name == "Progress")
             or (isinstance(node, ast.FunctionDef) and node.name == "validate_request")]
    namespace = dict(ROBOT_ID="G2A0104C300331", pose7=lambda value: value,
                     checked_chunk=lambda value: value)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["Progress"]()


class OperatorProtocolFixture(Fixture):
    """Actual client loop + actual executor discard accounting and human gate.

    Robot feedback, model outputs and decisions are synthetic. The transport is
    an in-memory function and no physical command, GPU, broker or service exists.
    """

    def __init__(self, decision="confirm", corrupt_discard=False):
        super().__init__(snapshots=[self.snapshot(stamp) for stamp in (100, 200, 400)])
        for snapshot in self.snapshots:
            snapshot.metadata["right_eef_xyz_quaternion_xyzw"] = list(POSE)
        self.contract.robot_id = "G2A0104C300331"
        self.profile.update(record_release_observations=False, coupled_workflow=True,
                            operator_placement_confirmation=True)
        self.progress = actual_progress()
        self.executor_report = dict(receipts=[], planned_windows=0, rejections=0)
        self.state = self.ready()
        self.gate = OperatorPlacementGate("task-new", IDENTITY, translation_m=.0005)
        self.decision = decision
        self.corrupt_discard = corrupt_discard
        self.operator_polls = 0
        self.motion_sequences = []

    def ready(self, **extra):
        return super().ready(robot_id="G2A0104C300331", **extra)

    def request(self, payload):
        self.events.append(payload["op"])
        if payload["op"] == "info":
            self.info_count += 1
            if self.info_count == 1:
                return self.ready(status="PREWARMED", ready=False)
            if self.state.get("operator_confirmation"):
                self.operator_polls += 1
                if self.operator_polls >= 2:
                    pending = self.state["operator_confirmation"]
                    self.events.append("human:" + pending["stage"])
                    self.gate.decide(dict(pending, decision=self.decision))
                    try:
                        self.gate.consume(POSE, pending["gripper_position"], pending["requested_feedback_ns"] + 1)
                    except OperatorConfirmationRejected:
                        self.state["result"] = dict(status="FAILED", task_completed=False)
                    else:
                        self.state.update(ready=True, status="READY")
                    self.state.pop("operator_confirmation", None)
                    self.operator_polls = 0
            return copy.deepcopy(self.state)
        if payload["op"] != "submit_window":
            raise AssertionError("unexpected RPC: " + payload["op"])
        self.payloads.append(copy.deepcopy(payload))
        self.progress.accept(payload, "TEST_SENSOR_CLOCK")
        if payload["sequence"] == 0:
            receipt = discard_release_prediction(self.progress, self.state, self.executor_report,
                                                 dict(phase="PLACEMENT", release_reference=None))
            if self.corrupt_discard:
                receipt["executed"] = True
            self.state["operator_confirmation"] = self.gate.begin("release", POSE, 0., 100)
        elif payload["sequence"] == 1:
            if not self.gate.release_is_authorized(POSE, 0., payload["observation_ns"]):
                raise AssertionError("client attempted release without fresh human authorization")
            self.motion_sequences.append(payload["sequence"])
            self.gate.note_release_executed(-.785)
            self.progress.finish(verified=True)
            self.executor_report["planned_windows"] += 1
            self.state.update(ready=False, sequence=self.progress.sequence,
                              last_receipt=dict(sequence=1, status="COMPLETED"))
            self.state["operator_confirmation"] = self.gate.begin("placement", POSE, -.785, 300)
        else:
            if "placement" not in self.gate.confirmations:
                raise AssertionError("withdrawal before post-release physical placement confirmation")
            self.motion_sequences.append(payload["sequence"])
            self.progress.finish(verified=True)
            self.executor_report["planned_windows"] += 1
            self.state["result"] = dict(status="PASS_TEST_PROTOCOL", task_completed=True,
                                        placement_verification=self.gate.completion_proof())
        return dict(status="PENDING")

    def run(self):
        self.functions["run_cycles"](
            self.robot, self.policy, self.request, self.contract, self.report,
            maximum=3, execute=True,
        )


class ClientExecutorOperatorProtocolTests(unittest.TestCase):
    def test_discard_confirm_reobserve_release_confirm_reobserve_return(self):
        fixture = OperatorProtocolFixture()
        fixture.run()
        self.assertEqual([payload["sequence"] for payload in fixture.payloads], [0, 1, 2])
        self.assertEqual([payload["source_snapshot_token"] for payload in fixture.payloads],
                         ["snapshot-100", "snapshot-200", "snapshot-400"])
        self.assertEqual([payload["observation_ns"] for payload in fixture.payloads], [100, 200, 400])
        # The discarded sequence was admitted and resolved exactly once, but
        # never counted as a rejection, executed window, or completed action.
        self.assertEqual(fixture.motion_sequences, [1, 2])
        self.assertEqual(fixture.progress.completed, 2)
        self.assertEqual(fixture.executor_report["planned_windows"], 2)
        self.assertEqual(fixture.executor_report["rejections"], 0)
        self.assertTrue(fixture.report["cycles"][0]["prediction_discarded_for_operator_confirmation"])
        self.assertEqual([cycle["submit_attempts"] for cycle in fixture.report["cycles"]], [1, 1, 1])
        self.assertLess(fixture.events.index("human:release"), fixture.events.index("infer:snapshot-200"))
        self.assertLess(fixture.events.index("human:placement"), fixture.events.index("infer:snapshot-400"))
        self.assertTrue(fixture.report["result"]["task_completed"])

    def test_release_reject_or_cancel_never_submits_another_prediction(self):
        for decision in ("reject", "cancel"):
            with self.subTest(decision=decision):
                fixture = OperatorProtocolFixture(decision=decision)
                fixture.run()
                self.assertEqual(len(fixture.payloads), 1)
                self.assertEqual(fixture.motion_sequences, [])
                self.assertEqual(fixture.progress.completed, 0)
                self.assertEqual(fixture.executor_report["rejections"], 0)
                self.assertFalse(fixture.report["result"]["task_completed"])

    def test_discard_without_explicit_no_motion_receipt_aborts(self):
        fixture = OperatorProtocolFixture(corrupt_discard=True)
        with self.assertRaisesRegex(RuntimeError, "no-motion proof"):
            fixture.run()
        self.assertEqual(len(fixture.payloads), 1)
        self.assertEqual(fixture.motion_sequences, [])


if __name__ == "__main__":
    unittest.main()
