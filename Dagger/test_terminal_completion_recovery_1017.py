"""Regression tests for terminal transport-reset completion recovery."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
LAUNCHER = HERE / "runtime/agibot/scripts/run_agi2_groot.py"


def load_launcher():
    spec = importlib.util.spec_from_file_location("run_agi2_groot_recovery_test", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TerminalCompletionRecovery1017Tests(unittest.TestCase):
    def setUp(self):
        self.launcher = load_launcher()
        self.previous = {
            key: os.environ.get(key)
            for key in (
                "AGI1_TASK_ID",
                "AGI1_CHECKPOINT_IDENTITY_JSON",
                "AGI1_EXECUTION_SLOT_ID",
            )
        }
        os.environ["AGI1_TASK_ID"] = "wxf-transport-reset-regression"
        os.environ["AGI1_CHECKPOINT_IDENTITY_JSON"] = json.dumps(
            {
                "schema": 1,
                "model_path": "/home/huang/grr/g2_datasets/xichong_1017/checkpoint-5000",
                "checkpoint_fingerprint": "test-fingerprint",
            }
        )
        os.environ["AGI1_EXECUTION_SLOT_ID"] = "slot-transport-reset-regression"

    def tearDown(self):
        for key, value in self.previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    @staticmethod
    def successful_robot_result():
        return {
            "status": "PASS_COUPLED_WORKFLOW_MODEL_STATIONARY",
            "task_completed": True,
            "completed_windows": 7,
            "motion_calls_attempted": 7,
            "error": None,
        }

    def test_transport_reset_recovers_bound_completion_from_collected_result(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.completed"
            published = self.launcher.recover_fast_completion_from_collected_result(
                path, self.successful_robot_result(), {"stopped": True}
            )
            self.assertTrue(published)
            proof = json.loads(path.read_text())
            self.assertEqual(proof["task_id"], "wxf-transport-reset-regression")
            self.assertEqual(proof["execution_slot_id"], "slot-transport-reset-regression")
            self.assertEqual(
                proof["checkpoint_identity"]["model_path"],
                "/home/huang/grr/g2_datasets/xichong_1017/checkpoint-5000",
            )
            self.assertEqual(
                proof["acknowledgement"],
                "endpoint_verified_watchdog_clear_gdk_released",
            )

    def test_recovery_refuses_to_publish_before_robot_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.completed"
            with self.assertRaisesRegex(RuntimeError, "robot runtime stops"):
                self.launcher.recover_fast_completion_from_collected_result(
                    path, self.successful_robot_result(), {"stopped": False}
                )
            self.assertFalse(path.exists())

    def test_unsuccessful_robot_result_never_creates_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.completed"
            result = self.successful_robot_result()
            result["task_completed"] = False
            self.assertFalse(
                self.launcher.recover_fast_completion_from_collected_result(
                    path, result, {"stopped": True}
                )
            )
            self.assertFalse(path.exists())

    def test_existing_early_completion_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task.completed"
            path.write_text("early-proof")
            self.assertFalse(
                self.launcher.recover_fast_completion_from_collected_result(
                    path, self.successful_robot_result(), {"stopped": True}
                )
            )
            self.assertEqual(path.read_text(), "early-proof")

    def test_recovery_is_wired_after_runtime_stopped_check(self):
        source = LAUNCHER.read_text()
        stopped_check = source.index('if not runtime.get("stopped")')
        recovery_call = source.index(
            "recover_fast_completion_from_collected_result(", stopped_check
        )
        self.assertGreater(recovery_call, stopped_check)


if __name__ == "__main__":
    unittest.main()
