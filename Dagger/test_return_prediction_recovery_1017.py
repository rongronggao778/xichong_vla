"""Recorded withdrawal + no-motion recovery tests, with no hardware access."""

import ast
import copy
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import queue
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch

ROOT = Path(os.environ.get("XICHONG_TEST_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "runtime/agibot/tools"))
sys.path.insert(0, str(ROOT / "runtime"))
import g2_continuous_contract as contract
import test_submit_latency_1017 as submit_tests
from test_prediction_freshness_1017 import FreshnessFixture

submit_tests.SCRIPT = ROOT / "runtime/agibot/scripts/run_agi2_continuous.py"


def autonomous_profile(value):
    value.update(coupled_workflow=True, release_position_gate="model_output",
                 operator_placement_confirmation=False)


class ReturnPredictionRecovery1017Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads((ROOT / "return_recovery_incident_1017.json").read_text())

    def setUp(self):
        self.cfg = copy.deepcopy(self.fixture["profile.json"])
        self.anchor = copy.deepcopy(self.fixture["cycle_0007/settled_anchor.json"])

    def test_rejected_withdrawals_resample_without_relaxing_translation_or_rotation(self):
        for sequence in (8, 9, 10):
            with self.subTest(sequence=sequence):
                request = copy.deepcopy(self.fixture[f"cycle_{sequence:04}/request.json"])
                target = contract.window(self.anchor, request, self.cfg)
                self.assertGreater(target["action_count"], 0)
                self.assertIsNone(target["partial_model_target"])
                points = [self.anchor["pose"], *[p[:7] for p in target["trajectory"]]]
                for a, b in zip(points, points[1:]):
                    distance, rotation = contract.delta(a, b)
                    self.assertLessEqual(distance, self.cfg["max_interpolated_translation_m"] + 1e-10)
                    self.assertLessEqual(rotation, self.cfg["max_interpolated_rotation_deg"] + 1e-8)
                for index in target["model_indices"]:
                    actual = target["trajectory"][(index + 1) * target["samples_per_action"] - 1]
                    distance, rotation = contract.delta(actual[:7], request["targets"][index][:7])
                    self.assertLess(distance, 1e-10)
                    self.assertLess(rotation, 1e-5)
                    self.assertAlmostEqual(actual[7], request["targets"][index][7])

    def test_robot_can_refine_unsent_ik_path_without_changing_model_endpoints(self):
        request = copy.deepcopy(self.fixture["cycle_0009/request.json"])
        first = contract.window(self.anchor, request, self.cfg)
        request["robot_interpolation_substeps"] = first["samples_per_action"] * 2
        refined = contract.window(self.anchor, request, self.cfg)
        self.assertEqual(refined["samples_per_action"], first["samples_per_action"] * 2)
        self.assertEqual(first["model_indices"], refined["model_indices"])
        self.assertAlmostEqual(first["path_m"], refined["path_m"])
        for a, b in zip(first["trajectory"][-1], refined["trajectory"][-1]):
            self.assertAlmostEqual(a, b)

    def test_recoverable_vetoes_do_not_become_failures_after_three_predictions(self):
        errors = (
            "ValueError: window_translation_limit", "ValueError: window_rotation_limit",
            "RuntimeError: waypoint 0 joint step 0.083232rad exceeds 0.080000rad",
            "prediction expired: 909.120 ms", "local planning deadline exceeded",
            "source observation differs from current anchor",
        )
        for error in errors:
            with self.subTest(error=error):
                self.assertFalse(contract.stop_after_prediction_rejection(error, 100, self.cfg))

    def test_collision_asset_and_invalid_target_failures_are_not_reclassified(self):
        for error in ("collision detected", "preflight asset changed", "invalid XYZ/XYZW pose",
                      "joint position limit", "workspace_limit"):
            with self.subTest(error=error):
                self.assertTrue(contract.stop_after_prediction_rejection(error, 3, self.cfg))
                self.assertFalse(contract.recoverable_prediction_rejection(error))

    def test_legacy_rejection_budget_is_unchanged(self):
        self.cfg["release_position_gate"] = "station_match"
        self.assertTrue(contract.stop_after_prediction_rejection("window_translation_limit", 3, self.cfg))

    def test_five_fresh_predictions_can_recover_without_any_stale_submission(self):
        fixture = FreshnessFixture([800, 800, 800, 800, 80])
        autonomous_profile(fixture.profile)
        fixture.snapshots = [fixture.snapshot(stamp) for stamp in (100, 200, 300, 400, 500)]
        for snapshot in fixture.snapshots:
            snapshot.metadata.update(sensor_age_at_capture_end_ms=60., capture_duration_ms=27.)
        fixture.run()
        self.assertEqual(fixture.capture_count, 5)
        self.assertEqual(len(fixture.payloads), 1)
        self.assertEqual(fixture.payloads[0]["source_snapshot_token"], "snapshot-500")
        self.assertEqual(len(fixture.report["discarded_predictions"]), 4)
        self.assertTrue(fixture.report["result"]["task_completed"])

    def test_four_explicit_no_motion_receipts_do_not_consume_completed_cycle_budget(self):
        class ReobservingFixture(submit_tests.Fixture):
            def __init__(self):
                super().__init__(snapshots=[self.snapshot(i) for i in (100, 200, 300, 400, 500)])
                autonomous_profile(self.profile)
                self.profile["record_release_observations"] = False
                self.final_receipt_observed = False

            def request(self, payload):
                if payload["op"] == "submit_window":
                    self.payloads.append(copy.deepcopy(payload))
                    return {"status": "PENDING"}
                if payload["op"] != "info":
                    raise AssertionError("no rejected action may be replayed or force-finished")
                self.info_count += 1
                if self.info_count == 1:
                    return self.ready(status="PREWARMED", ready=False)
                if not self.payloads:
                    return self.ready()
                sequence = len(self.payloads) - 1
                if len(self.payloads) >= 5 and self.final_receipt_observed:
                    return self.ready(result={"status": "PASS_TEST_TERMINAL", "task_completed": True})
                status = "COMPLETED" if len(self.payloads) == 5 else "REJECTED_NO_MOTION"
                self.final_receipt_observed = status == "COMPLETED"
                return self.ready(sequence=sequence + 1,
                                  last_receipt={"sequence": sequence, "status": status})

        fixture = ReobservingFixture()
        fixture.run()
        self.assertEqual(len(fixture.payloads), 5)
        self.assertEqual([p["sequence"] for p in fixture.payloads], list(range(5)))
        self.assertEqual(len({p["source_snapshot_token"] for p in fixture.payloads}), 5)
        self.assertTrue(fixture.report["result"]["task_completed"])

    def test_lost_submit_reply_is_never_retried_even_in_autonomous_mode(self):
        fixture = submit_tests.Fixture(submit_error=ConnectionResetError("unknown submission"))
        autonomous_profile(fixture.profile)
        with self.assertRaises(ConnectionResetError):
            fixture.run()
        self.assertEqual(len(fixture.payloads), 1)
        self.assertNotIn("result", fixture.report)

    def run_planner_with_simulated_first_failure(self, error):
        script = ROOT / "runtime/agibot/robot/g2_groot_continuous.py"
        tree = ast.parse(script.read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "planner")
        solve_calls = []
        stop = threading.Event()
        incoming = queue.Queue()
        replies = []

        def put_reply(value):
            replies.append(value)
            stop.set()

        class FakePlannerClient:
            def __init__(self, source):
                self.source = source

            def info(self):
                return {"assets": {}, "instance_id": "offline-planner-instance", "preload_s": 0.}

            def solve(self, job, *, coupled_gripper):
                # Model the IPC result at the planner boundary. The real
                # window/refinement loop still runs from production source.
                trajectory = Path(job) / "targets.json"
                output = Path(job) / "ik.json"
                solve_calls.append(len(json.loads(trajectory.read_text())["trajectory"]))
                if trajectory.parent.name != "warmup" and len(solve_calls) == 2:
                    raise RuntimeError(error)
                output.write_text(json.dumps({
                    "planner_runtime_load_seconds": 0., "ik_seconds": 0.,
                    "collision_model_seconds": 0., "collision_proof_seconds": 0.,
                    "planner_total_seconds": 0., "planner_runtime_cache_hit": True,
                }))

        def check_plan(job, cfg):
            request = json.loads((job / "request.json").read_text())
            anchor = json.loads((job / "anchor.json").read_text())
            target = json.loads((job / "targets.json").read_text())
            self.assertEqual(target, contract.window(anchor, request, cfg))
            return request, anchor, target, None, {"duration_s": 1.}

        namespace = dict(
            Path=Path, queue=queue, os=os, json=json, time=time,
            contextlib=contextlib, io=io, window=contract.window,
            autonomous_model_workflow=contract.autonomous_model_workflow,
            joint_step_prediction_rejection=contract.joint_step_prediction_rejection,
            planning_limit_ms=contract.planning_limit_ms, checked_plan=check_plan,
            save=lambda path, value: path.write_text(json.dumps(value)),
            immutable_asset_identity=lambda path: {"offline_stub": True},
            MODEL=Path("offline-model"), SRDF=Path("offline-srdf"), CONFIG=Path("offline-config"),
        )
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(script), "exec"), namespace)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job = root / "test_job"
            job.mkdir()
            request = copy.deepcopy(self.fixture["cycle_0009/request.json"])
            incoming.put((str(job), request, self.anchor))
            planner_module = types.ModuleType("g2_faststart_planner_client")
            planner_module.PlannerClient = FakePlannerClient
            with patch.dict(sys.modules, g2_faststart_planner_client=planner_module):
                namespace["planner"](root, root, self.anchor, self.cfg, incoming,
                                     types.SimpleNamespace(put=put_reply), stop)
            self.assertEqual(len(replies), 1)
            return replies[0][1], solve_calls, request

    def test_joint_step_failure_replans_denser_before_any_submission(self):
        answer, calls, request = self.run_planner_with_simulated_first_failure(
            "waypoint 0 joint step 0.083232rad exceeds 0.080000rad"
        )
        self.assertEqual(answer["status"], "PLANNED")
        self.assertEqual(len(calls), 3)  # warmup, original IK, denser IK
        self.assertEqual(calls[-1], calls[-2] * 2)
        self.assertEqual(request["robot_interpolation_substeps"], 6)

    def test_collision_proof_failure_is_not_a_denser_ik_retry(self):
        answer, calls, request = self.run_planner_with_simulated_first_failure(
            "collision detected"
        )
        self.assertEqual(answer["status"], "REJECTED")
        self.assertEqual(len(calls), 2)
        self.assertNotIn("robot_interpolation_substeps", request)


if __name__ == "__main__":
    unittest.main()
