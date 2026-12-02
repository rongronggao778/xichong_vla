"""Offline PHC probe validation; no physical clock or remote network access."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest
import threading


HERE = Path(__file__).parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


probe = load("read_only_age_probe_1017")
benchmark = load("benchmark_observation_submit_1017")


class Clock:
    domain = probe.DOMAIN

    def __init__(self):
        self.calls = 0

    def now_ns(self):
        self.calls += 1
        return 1_100_000_000


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.packet = dict(op="BENCHMARK_DATA", robot_id=probe.ROBOT_ID,
                           clock_domain=probe.DOMAIN, observation_ns=1_000_000_000,
                           source_pose=[0] * 7, targets=[[0] * 8] * 16)

    def test_only_info_and_inert_data_are_allowed(self):
        for op in ("submit_window", "arm_session", "start_fixed_return", "finish",
                   "PREPARE", "START", "confirm_operator_placement"):
            with self.subTest(operation=op), self.assertRaises(ValueError):
                probe.evaluate_packet(dict(self.packet, op=op), self.clock)
        self.assertEqual(self.clock.calls, 0)

    def test_robot_identity_mismatch_rejected_before_clock_read(self):
        with self.assertRaisesRegex(ValueError, "robot_id mismatch"):
            probe.evaluate_packet(dict(self.packet, robot_id="OTHER_ROBOT"), self.clock)
        self.assertEqual(self.clock.calls, 0)

    def test_wrong_clock_domain_rejected_before_clock_read(self):
        with self.assertRaisesRegex(ValueError, "clock domain mismatch"):
            probe.evaluate_packet(dict(self.packet, clock_domain="wall_clock"), self.clock)
        self.assertEqual(self.clock.calls, 0)

    def test_real_age_uses_only_receiver_phc_and_observation_phc(self):
        reply = probe.evaluate_packet(self.packet, self.clock)
        self.assertEqual(reply["receiver_age_ms"], 100)
        self.assertEqual(reply["motor_commands_sent"], 0)
        self.assertEqual(reply["control_api_exposed"], False)
        for key in ("targets", "source_pose", "source_snapshot_token"):
            self.assertNotIn(key, reply)

    def test_info_never_samples_device(self):
        reply = probe.evaluate_packet(dict(op="info"), self.clock)
        self.assertEqual(reply["allowed_operations"], ["info", "BENCHMARK_DATA"])
        self.assertEqual(self.clock.calls, 0)
        with self.assertRaises(ValueError):
            probe.evaluate_packet(dict(op="info", targets=[]), self.clock)

    def test_future_timestamp_and_boolean_timestamp_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "future"):
            probe.evaluate_packet(dict(self.packet, observation_ns=1_200_000_000), self.clock)
        with self.assertRaisesRegex(ValueError, "invalid observation"):
            probe.evaluate_packet(dict(self.packet, observation_ns=True), self.clock)

    def test_unknown_fields_and_nonfinite_json_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "unexpected diagnostic fields"):
            probe.evaluate_packet(dict(self.packet, execute=True), self.clock)
        with self.assertRaises(ValueError):
            probe.json.loads('{"op":"BENCHMARK_DATA","targets":[NaN]}',
                             parse_constant=probe.reject_nonfinite)

    def test_probe_imports_only_stdlib_and_read_only_clock(self):
        tree = ast.parse((HERE / "read_only_age_probe_1017.py").read_text())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module)
        self.assertEqual(names - {"argparse", "hashlib", "json", "pathlib", "signal", "socket",
                                  "socketserver", "sys", "threading", "time", "g2_ptp_clock"}, set())

    def test_same_connection_accepts_multiple_data_frames_and_rejects_control(self):
        spec = importlib.util.spec_from_file_location(
            "persistent_executor_test", HERE / "runtime/agibot/tools/g2_executor_client.py",
        )
        transport = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(transport)
        stopping = threading.Event()
        server = probe.make_server(0, self.clock, stopping)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with transport.PersistentExecutorClient(server.server_address[1]) as client:
                info = client.request(dict(op="info"))
                self.assertEqual(info["status"], "READ_ONLY_PROBE_READY")
                first = client.request(self.packet)
                blocked = client.request(dict(self.packet, op="arm_session"))
                wrong_domain = client.request(dict(self.packet, clock_domain="wall_clock"))
                second = client.request(self.packet)
                self.assertEqual(first["receiver_age_ms"], 100)
                self.assertEqual(blocked["status"], "ERROR")
                self.assertEqual(wrong_domain["status"], "ERROR")
                self.assertEqual(second["receiver_age_ms"], 100)
                self.assertEqual(client.connection_count, 1)
                self.assertEqual(client.info_reconnects, 0)
                self.assertEqual(self.clock.calls, 2)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    def test_benchmark_refuses_executor_ports_before_connecting(self):
        for port in (9107, 19107, 19277, 19109, 5556):
            with self.subTest(port=port), self.assertRaises(ValueError):
                benchmark.RemoteAgeProbe(port, probe.ROBOT_ID, probe.DOMAIN)

    def test_benchmark_requires_probe_schema_robot_and_domain(self):
        client = benchmark.RemoteAgeProbe.__new__(benchmark.RemoteAgeProbe)
        client.robot_id, client.clock_domain = probe.ROBOT_ID, probe.DOMAIN
        client.validate_reply(probe.probe_info())
        for field, value in (("schema", "executor"), ("robot_id", "OTHER"),
                             ("sensor_clock_domain", "wall"), ("control_api_exposed", True),
                             ("motor_commands_sent", 1)):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                client.validate_reply(dict(probe.probe_info(), **{field: value}))


if __name__ == "__main__":
    unittest.main()
