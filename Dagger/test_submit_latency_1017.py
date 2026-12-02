"""CPU-only submit ordering/freshness tests; no robot, broker, or model calls.

Load the script's actual function AST to keep these protocol and ordering tests
independent of optional GR00T/GPU packages. Sensor and executor fakes never make
network calls; only the compact-RPC test uses a disposable loopback socket.
"""

import ast
import copy
import json
import importlib.util
from pathlib import Path
import socket
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import patch


SCRIPT = Path(__file__).parent / "runtime/agibot/scripts/run_agi2_continuous.py"
sys.path.insert(0, str(Path(__file__).parent / "runtime"))
from agibot.tools.g2_prediction_freshness import MAX_PREDICTION_ATTEMPTS, prediction_preflight


def load_functions(clock, events):
    tree = ast.parse(SCRIPT.read_text())
    functions = ast.Module(
        body=[node for node in tree.body if isinstance(node, ast.FunctionDef)],
        type_ignores=[],
    )
    namespace = dict(
        time=clock,
        json=json,
        socket=socket,
        plain=lambda action: events.append("plain_action") or action,
        sensor_stamp=lambda metadata: min(i["timestamp_ns"] for i in metadata["images"]),
        MAX_PREDICTION_ATTEMPTS=MAX_PREDICTION_ATTEMPTS,
        prediction_preflight=prediction_preflight,
    )
    exec(compile(functions, str(SCRIPT), "exec"), namespace)
    return namespace


class Clock:
    def __init__(self):
        self.value = 1.0

    def monotonic(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds

    def advance_ms(self, milliseconds):
        self.value += milliseconds / 1000


class Targets(list):
    def tolist(self):
        return list(self)


class Fixture:
    def __init__(self, *, receipt_status="COMPLETED", terminal=False, submit_error=None,
                 stationary=False, snapshots=None):
        self.clock = Clock()
        self.events = []
        self.functions = load_functions(self.clock, self.events)
        self.report = dict(cycles=[])
        self.payloads = []
        self.submit_error = submit_error
        self.terminal = terminal
        self.receipt_status = receipt_status
        self.stationary = stationary
        self.snapshots = snapshots or [self.snapshot(100)]
        self.capture_count = 0
        self.info_count = 0
        self.imwrites = []
        self.profile = dict(record_release_observations=True)
        if stationary:
            self.profile.update(execution_strategy="stationary_segmented")
        self.robot = types.SimpleNamespace(
            get_info=lambda: {},
            get_snapshot=self.capture,
        )
        self.policy = types.SimpleNamespace(
            get_modality_config=lambda: {},
            get_action=self.infer,
        )
        self.contract = types.SimpleNamespace(
            robot_id="TEST_ROBOT",
            validate_bridge=lambda info: None,
            validate_modality=lambda config: None,
            observation=self.observation,
            decode=self.decode,
        )
        self.cv2 = types.SimpleNamespace(
            COLOR_RGB2BGR=7,
            cvtColor=lambda image, mode: image,
            imwrite=self.slow_imwrite,
        )

    @staticmethod
    def snapshot(stamp):
        return types.SimpleNamespace(
            metadata=dict(
                images=[dict(timestamp_ns=stamp), dict(timestamp_ns=stamp + 1)],
                sensor_clock_domain="TEST_SENSOR_CLOCK",
                right_eef_tf_timestamp_ns=stamp + 2,
                right_joint_health=dict(timestamp=stamp + 3),
                right_eef_xyz_quaternion_xyzw=[0, 0, 1, 0, 0, 0, 1],
                snapshot_token=f"snapshot-{stamp}",
            ),
            client_timing_ms=dict(request_roundtrip_ms=180.0, decode_and_hash_ms=20.0),
            head_color_rgb=f"head-input-{stamp}",
            hand_right_rgb=f"wrist-input-{stamp}",
        )

    def ready(self, **extra):
        value = dict(
            backend="groot_continuous_hold_v1", robot_id="TEST_ROBOT",
            execution_enabled=True, ready=True, status="READY", sequence=0,
            profile=self.profile,
        )
        if self.stationary:
            value["stationary_permit"] = dict(sequence=0, token="permit-0", not_before_ns=100)
        value.update(extra)
        return value

    def request(self, payload):
        self.events.append(payload["op"])
        if payload["op"] == "submit_window":
            self.payloads.append(copy.deepcopy(payload))
            self.submit_at = self.clock.monotonic()
            self.clock.advance_ms(8)
            if self.submit_error:
                raise self.submit_error
            return dict(status="PENDING")
        if payload["op"] == "info":
            self.info_count += 1
            if self.info_count == 1:
                return self.ready(status="PREWARMED", ready=False)
            if self.info_count == 2:
                return self.ready()
            if self.info_count == 3 and not self.terminal:
                return self.ready(last_receipt=dict(
                    sequence=0, status=self.receipt_status,
                    error="release_intent: invalid" if self.receipt_status == "REJECTED_NO_MOTION" else "",
                ))
            return self.ready(result=dict(status="DONE", task_completed=True))
        raise AssertionError(f"unexpected operation: {payload}")

    def capture(self):
        self.events.append("capture")
        self.clock.advance_ms(200)
        snapshot = self.snapshots[self.capture_count]
        self.capture_count += 1
        return snapshot

    def observation(self, snapshot):
        self.events.append("observation")
        self.clock.advance_ms(3)
        return snapshot.metadata["snapshot_token"]

    def infer(self, observation):
        self.events.append("infer:" + observation)
        self.clock.advance_ms(80)
        return {"new_checkpoint_action": [1, 2, 3]}, None

    def decode(self, action, pose):
        self.events.append("decode")
        self.clock.advance_ms(2)
        return Targets([[0, 0, 1, 0, 0, 0, 1, -0.4]] * 16)

    def slow_imwrite(self, path, image):
        self.events.append("imwrite")
        self.imwrites.append((path, image))
        # Two seconds of deliberate evidence I/O would violate the 750 ms
        # budget if it occurred before submit. Advance only this fake clock.
        self.clock.advance_ms(1000)
        return True

    def run(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, cv2=self.cv2):
            self.functions["run_cycles"](
                self.robot, self.policy, self.request, self.contract, self.report,
                maximum=1, execute=True, evidence_dir=Path(directory),
            )


class SubmitOrderingTests(unittest.TestCase):
    def test_slow_image_writes_and_raw_report_conversion_happen_after_submit(self):
        fixture = Fixture()
        fixture.run()
        events = fixture.events
        self.assertLess(events.index("submit_window"), events.index("plain_action"))
        self.assertLess(events.index("submit_window"), events.index("imwrite"))
        self.assertEqual(len(fixture.imwrites), 2)
        self.assertAlmostEqual(fixture.submit_at - 1.0, 0.285)
        cycle = fixture.report["cycles"][0]
        self.assertAlmostEqual(cycle["evidence_persistence_ms"], 2000)
        self.assertEqual(cycle["submit_attempts"], 1)
        self.assertEqual(cycle["raw_action"], {"new_checkpoint_action": [1, 2, 3]})
        self.assertIn("head-input-100", str(fixture.imwrites))
        self.assertIn("wrist-input-100", str(fixture.imwrites))

    def test_client_stage_durations_are_complete_and_use_only_client_clock(self):
        fixture = Fixture()
        fixture.run()
        cycle = fixture.report["cycles"][0]
        timing = cycle["client_timing_ms"]
        expected = dict(
            capture_request_to_snapshot_return_ms=200,
            observation_build_ms=3, policy_roundtrip_ms=80,
            targets_decode_ms=2, payload_build_ms=0,
            snapshot_return_to_submit_ms=85, capture_request_to_submit_ms=285,
            submit_roundtrip_ms=8,
        )
        self.assertEqual(set(timing), set(expected))
        for key, value in expected.items():
            self.assertAlmostEqual(timing[key], value, msg=key)
        self.assertEqual(cycle["client_timing_clock"], "client_monotonic")
        self.assertEqual(cycle["observation_timing_ms"], fixture.snapshots[0].client_timing_ms)
        payload = fixture.payloads[0]
        self.assertNotIn("submit_roundtrip_ms", payload["client_timing_ms"])
        self.assertEqual(payload["observation_ns"], 100)
        self.assertEqual(payload["source_snapshot_token"], "snapshot-100")
        self.assertEqual(payload["clock_domain"], "TEST_SENSOR_CLOCK")
        self.assertNotIn("verification_wait_ns", payload)
        self.assertNotIn("age_limit", payload)

    def test_lost_submit_reply_never_resends_and_keeps_original_evidence(self):
        fixture = Fixture(submit_error=TimeoutError("lost acceptance reply"))
        with self.assertRaisesRegex(TimeoutError, "lost acceptance"):
            fixture.run()
        self.assertEqual(len(fixture.payloads), 1)
        self.assertEqual(fixture.capture_count, 1)
        self.assertEqual(fixture.info_count, 2)
        self.assertEqual(len(fixture.imwrites), 2)
        self.assertEqual(fixture.report["cycles"][0]["submit_attempts"], 1)
        self.assertEqual(fixture.report.get("result"), None)

    def test_terminal_result_still_records_cycle_evidence(self):
        fixture = Fixture(terminal=True)
        fixture.run()
        self.assertEqual(fixture.report["result"]["status"], "DONE")
        self.assertEqual(len(fixture.imwrites), 2)
        self.assertEqual(len(fixture.payloads), 1)

    def test_rejected_window_has_no_second_submit_or_reused_observation(self):
        fixture = Fixture(receipt_status="REJECTED_NO_MOTION")
        fixture.run()
        self.assertEqual(len(fixture.payloads), 1)
        self.assertEqual(fixture.capture_count, 1)
        self.assertEqual(fixture.report["cycles"][0]["receipt"]["status"], "REJECTED_NO_MOTION")

    def test_stationary_retake_uses_fresh_token_and_keeps_permit(self):
        fixture = Fixture(stationary=True, snapshots=[Fixture.snapshot(80), Fixture.snapshot(120)])
        fixture.run()
        self.assertEqual(fixture.capture_count, 2)
        self.assertEqual(fixture.payloads[0]["source_snapshot_token"], "snapshot-120")
        self.assertEqual(fixture.payloads[0]["observation_ns"], 120)
        self.assertEqual(fixture.payloads[0]["stationary_token"], "permit-0")
        self.assertNotIn("infer:snapshot-80", fixture.events)
        self.assertIn("infer:snapshot-120", fixture.events)
        self.assertEqual(fixture.report["cycles"][0]["capture_attempts"], 2)

    def test_evidence_write_failure_is_visible_and_does_not_change_result(self):
        fixture = Fixture()
        fixture.cv2.imwrite = lambda *args: False
        fixture.run()
        self.assertIn("cannot save", fixture.report["cycles"][0]["release_evidence_error"])
        self.assertEqual(fixture.report["result"]["status"], "DONE")
        self.assertEqual(len(fixture.payloads), 1)

    def test_evidence_write_failure_cannot_mask_lost_acceptance_reply(self):
        fixture = Fixture(submit_error=TimeoutError("unknown submit outcome"))
        fixture.cv2.imwrite = lambda *args: False
        with self.assertRaisesRegex(TimeoutError, "unknown submit outcome"):
            fixture.run()
        self.assertIn("release_evidence_error", fixture.report["cycles"][0])
        self.assertEqual(len(fixture.payloads), 1)


class OperatorWaitTests(unittest.TestCase):
    def test_operator_wait_longer_than_ready_timeout_does_not_consume_cycle(self):
        fixture = Fixture()
        ordinary_request = fixture.request
        info_calls = 0

        def request(payload):
            nonlocal info_calls
            if payload["op"] == "info":
                info_calls += 1
                if info_calls in (2, 3):
                    fixture.clock.advance_ms(20000)
                    self.assertNotIn("capture", fixture.events)
                    fixture.events.append("operator_wait")
                    return fixture.ready(
                        # Even a contradictory ready flag must not permit an
                        # action while explicit human confirmation is pending.
                        ready=True, operator_confirmation=dict(id="gate-0"),
                    )
            return ordinary_request(payload)

        fixture.request = request
        fixture.run()
        self.assertEqual(len(fixture.payloads), 1)
        self.assertEqual(fixture.capture_count, 1)
        self.assertLess(fixture.events.index("operator_wait"), fixture.events.index("capture"))

    def test_confirmation_at_start_blocks_even_warm_inference(self):
        fixture = Fixture()
        ordinary_request = fixture.request
        waiting = True

        def request(payload):
            nonlocal waiting
            if waiting:
                waiting = False
                fixture.events.append("initial_operator_wait")
                return fixture.ready(ready=False, operator_confirmation=dict(id="gate-start"))
            self.assertFalse(any(event.startswith("infer:") for event in fixture.events)) if fixture.info_count == 0 else None
            return ordinary_request(payload)

        fixture.request = request
        fixture.run()
        self.assertLess(fixture.events.index("initial_operator_wait"), fixture.events.index("capture"))
        self.assertEqual(len(fixture.payloads), 1)

    def test_terminal_failure_while_waiting_returns_without_capture_or_submit(self):
        fixture = Fixture()
        replies = iter([
            fixture.ready(ready=False, status="PREWARMED"),
            fixture.ready(ready=False, operator_confirmation=dict(id="gate-0")),
            fixture.ready(ready=False, result=dict(status="FAILED", task_completed=False)),
        ])
        fixture.request = lambda payload: next(replies)
        fixture.run()
        self.assertEqual(fixture.report["result"]["status"], "FAILED")
        self.assertEqual(fixture.capture_count, 0)
        self.assertEqual(fixture.payloads, [])

    def test_previous_release_gate_requires_new_snapshot_and_new_action(self):
        fixture = Fixture(snapshots=[Fixture.snapshot(100), Fixture.snapshot(200)])
        info_calls = 0
        submits = []

        def request(payload):
            nonlocal info_calls
            if payload["op"] == "submit_window":
                submits.append(copy.deepcopy(payload))
                return dict(status="PENDING")
            self.assertEqual(payload["op"], "info")
            info_calls += 1
            if info_calls == 1:
                return fixture.ready(status="PREWARMED", ready=False)
            if info_calls == 2:
                return fixture.ready()
            if info_calls in (3, 4):
                fixture.clock.advance_ms(20000)
                self.assertEqual(fixture.capture_count, 1)
                self.assertEqual(len(submits), 1)
                return fixture.ready(
                    ready=False, operator_confirmation=dict(id="release-confirm"),
                    last_receipt=dict(sequence=0, status="REJECTED_NO_MOTION"),
                )
            if info_calls in (5, 6):
                return fixture.ready(
                    sequence=1, last_receipt=dict(sequence=0, status="REJECTED_NO_MOTION"),
                )
            if info_calls == 7:
                return fixture.ready(
                    sequence=2, last_receipt=dict(sequence=1, status="COMPLETED"),
                )
            return fixture.ready(result=dict(status="DONE", task_completed=True))

        fixture.request = request
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, cv2=fixture.cv2):
            fixture.functions["run_cycles"](
                fixture.robot, fixture.policy, request, fixture.contract, fixture.report,
                maximum=2, execute=True, evidence_dir=Path(directory),
            )
        self.assertEqual([p["source_snapshot_token"] for p in submits], ["snapshot-100", "snapshot-200"])
        self.assertEqual([p["sequence"] for p in submits], [0, 1])
        self.assertIn("infer:snapshot-200", fixture.events)
        self.assertEqual(len(submits), 2)
        self.assertGreater(fixture.report["cycles"][0]["operator_confirmation_wait_ms"], 20000)

    def test_ordinary_ready_timeout_remains_enforced(self):
        fixture = Fixture()
        replies = lambda payload: fixture.ready(ready=False)
        with self.assertRaisesRegex(TimeoutError, "still not ready"):
            fixture.functions["wait_for_executor_ready"](
                replies, fixture.ready(ready=False), 0.1, False, "still not ready",
            )


class ReadOnlyBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = SCRIPT.parents[3] / "benchmark_observation_submit_1017.py"
        spec = importlib.util.spec_from_file_location("read_only_benchmark", path)
        cls.benchmark = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.benchmark)

    def test_age_bounds_use_elapsed_durations_without_cross_host_timestamps(self):
        metrics = {}
        self.benchmark.append_age_bounds(
            metrics, dict(sensor_age_at_capture_end_ms=80, capture_duration_ms=60,
                          capture_finished_monotonic_ns=999999999999999),
            200, 90, "serialized",
        )
        self.assertEqual(metrics, dict(
            age_lower_bound_at_serialized_ms=170,
            age_upper_bound_at_serialized_ms=370,
            age_tighter_upper_bound_at_serialized_ms=310,
        ))

    def test_sink_is_disposable_loopback_and_records_only_inert_data(self):
        encoded = json.dumps(dict(op=self.benchmark.SINK_OPERATION, targets=[[0.0] * 8] * 16)).encode() + b"\n"
        with self.benchmark.ReadOnlySink() as sink:
            self.assertEqual(sink.server.server_address[0], "127.0.0.1")
            receipt = sink.record(encoded)
            self.assertEqual(receipt["motor_commands_sent"], 0)
            self.assertEqual(receipt["bytes"], len(encoded))
            self.assertEqual(len(sink.records), 1)

    def test_summary_p50_p95_and_observation_stages(self):
        result = self.benchmark.summarize([
            dict(metrics_ms=dict(policy_ms=10), observation_timing_ms=dict(receive_images_ms=5)),
            dict(metrics_ms=dict(policy_ms=30), observation_timing_ms=dict(receive_images_ms=15)),
        ])
        self.assertEqual(result["policy_ms"]["p50"], 20)
        self.assertEqual(result["policy_ms"]["p95"], 29)
        self.assertEqual(result["observation.receive_images_ms"]["p50"], 10)


class CompactRpcTests(unittest.TestCase):
    def rpc_case(self, response):
        requests = []
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]

        def serve():
            with listener:
                connection, _ = listener.accept()
                with connection:
                    with connection.makefile("rb") as stream:
                        requests.append(stream.readline())
                    connection.sendall(response)

        thread = threading.Thread(target=serve, daemon=True)
        thread.start()
        functions = load_functions(Clock(), [])
        try:
            result = functions["rpc"](port, dict(op="info", values=[1, 2]))
        finally:
            thread.join(timeout=2)
        return result, requests

    def test_executor_json_is_compact(self):
        result, requests = self.rpc_case(b'{"status":"READY"}\n')
        self.assertEqual(result, dict(status="READY"))
        self.assertEqual(requests, [b'{"op":"info","values":[1,2]}\n'])

    def test_invalid_reply_raises_without_retry(self):
        with self.assertRaisesRegex(RuntimeError, "invalid executor response"):
            self.rpc_case(b'{"status":"READY"}')


if __name__ == "__main__":
    unittest.main()
