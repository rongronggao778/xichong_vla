"""Replay the actual monitor loop with recorded and synthetic gripper feedback."""

import ast
import copy
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest

import numpy as np

ROOT = Path(os.environ.get("XICHONG_TEST_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "runtime/agibot/tools"))
import g2_continuous_contract as contract
from g2_groot_window_core import RIGHT_JOINTS


class GripperExecutionFeedback1017Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads((ROOT / "gripper_tracking_incident_1017.json").read_text())
        script = ROOT / "runtime/agibot/robot/g2_groot_continuous.py"
        tree = ast.parse(script.read_text())
        loops = [
            n for n in ast.walk(tree) if isinstance(n, ast.While)
            and any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name)
                    and x.func.id == "coupled_gripper_tracking" for x in ast.walk(n))
        ]
        cls.monitor_code = compile(
            ast.Module(body=[min(loops, key=lambda n: len(list(ast.walk(n))))], type_ignores=[]),
            str(script), "exec",
        )
        worker = ROOT / "agi1_xichong_mqtt_worker.py"
        functions = [n for n in ast.parse(worker.read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name == "read_execution_failure_details"]
        namespace = {"Path": Path, "json": json, "re": re}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(worker), "exec"), namespace)
        cls.read_failure = staticmethod(namespace["read_execution_failure_details"])

    def run_monitor(self, recover=True, hardware_error=0, diagnostic=True):
        fixture = self.fixture
        anchor = fixture["cycle_0011/anchor.json"]
        target = fixture["cycle_0011/targets.json"]
        failure = fixture["result"]["last_feedback"]
        target_pose = target["trajectory"][-1][:7]
        target_grip = target["gripper_targets"][-1]
        frames = []
        # This is the exact sample which terminated the deployed executor.
        frames.append((0.62, failure["pose"], failure["joints"],
                       dict(failure["ends"]["right_end_state"]["end_states"][0])))
        for index in range(18):
            elapsed = 0.95 + index * 0.03 if recover else 0.95 + index * 0.2
            state = dict(position=target_grip if recover else 0., err_code=hardware_error, status=0)
            frames.append((elapsed, target_pose, failure["joints"], state))
        iterator = iter(frames)
        clock = types.SimpleNamespace(value=0.)

        def tick():
            elapsed, pose, joints, feedback = next(iterator)
            clock.value = elapsed
            return (np.asarray(pose), 1_000_000_000 + int(elapsed * 1e9), joints,
                    {"right_end_state": {"end_states": [feedback]}})

        cfg = dict(fixture["profile"], tracking_deviation_diagnostic_only=diagnostic)
        samples = []
        namespace = dict(
            tick=tick, time=types.SimpleNamespace(monotonic=lambda: clock.value,
                                                monotonic_ns=lambda: int(clock.value * 1e9)),
            active_deadline=3.8, began=0., timing={"duration_s": .8},
            point_to_path=lambda *args: 0., point_to_path_max_axis=lambda *args: 0.,
            path=None, joint_path=None, np=np, json=json, RIGHT_JOINTS=RIGHT_JOINTS,
            pose_delta=contract.delta, anchor=anchor, cfg=cfg,
            check_execution_tracking=contract.check_execution_tracking,
            coupled_gripper_tracking=contract.coupled_gripper_tracking,
            receipt={"target_pose": target_pose}, target=target, samples=samples,
            report={}, stable=0, previous_stamp=0,
            settling=contract.EndpointSettler(200), stop=types.SimpleNamespace(wait=lambda _: False),
        )
        with tempfile.TemporaryDirectory() as directory:
            job = Path(directory)
            (job / "sender_result.json").write_text(json.dumps(fixture["cycle_0011/sender_result.json"]))
            namespace["job"] = job
            exec(self.monitor_code, namespace)
        return namespace

    def test_exact_zero_position_failure_sample_is_diagnostic_and_not_endpoint(self):
        namespace = self.run_monitor()
        sample = namespace["samples"][0]
        self.assertEqual(sample["gripper_feedback"]["position"], 0.)
        self.assertTrue(sample["gripper_tracking"]["envelope_exceeded"])
        self.assertAlmostEqual(sample["gripper_endpoint_error"], .785)
        self.assertFalse(sample["settling"]["stable"])
        self.assertGreaterEqual(namespace["stable"], 3)
        self.assertTrue(namespace["samples"][-1]["settling"]["stable"])
        self.assertEqual(namespace["samples"][-1]["gripper_endpoint_error"], 0.)

    def test_persistent_closed_feedback_cannot_be_reported_as_success(self):
        with self.assertRaisesRegex(RuntimeError, "window endpoint did not converge"):
            self.run_monitor(recover=False)

    def test_real_hardware_error_does_not_become_diagnostic(self):
        with self.assertRaisesRegex(RuntimeError, "hardware error_code=7"):
            self.run_monitor(hardware_error=7)

    def test_legacy_strict_tracking_behavior_is_preserved(self):
        with self.assertRaisesRegex(RuntimeError, "coupled gripper trajectory envelope exceeded"):
            self.run_monitor(diagnostic=False)

    def test_nonfinite_and_physical_range_errors_remain_faults(self):
        for value in (float("nan"), float("inf"), -.9, .1):
            with self.subTest(position=value), self.assertRaises(RuntimeError):
                contract.coupled_gripper_tracking({"position": value}, [-.4, -.785], self.fixture["profile"])

    def test_transient_deviation_never_writes_success_or_changes_model_target(self):
        target_before = copy.deepcopy(self.fixture["cycle_0011/targets.json"])
        namespace = self.run_monitor()
        self.assertEqual(self.fixture["cycle_0011/targets.json"], target_before)
        self.assertNotIn("task_completed", namespace["report"])
        self.assertNotIn("status", namespace["report"])
        self.assertEqual(namespace["report"]["gripper_tracking_deviation_samples"], 1)

    def test_actual_task_log_exposes_specific_error_to_controller(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.log"
            path.write_text(self.fixture["log"])
            detail = self.read_failure(path)
        self.assertEqual(detail["inference_error"], "RuntimeError: coupled gripper trajectory envelope exceeded")
        self.assertEqual(detail["failure_phase"], "EXECUTING")
        self.assertEqual(detail["completed_windows"], 10)

    def test_unfinished_log_cannot_invent_a_completion_or_hide_exit_code(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.log"
            path.write_text('starting\n{"mode":"continuous",')
            self.assertEqual(self.read_failure(path), {})


if __name__ == "__main__":
    unittest.main()
