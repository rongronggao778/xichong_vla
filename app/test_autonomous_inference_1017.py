"""Offline regression tests for the model-1017 autonomous inference profile.

These tests do not connect to MQTT, initialize GDK, or send robot commands.
"""

import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
PROFILES = (
    "profile_h4x2.json",
    "profile_h8x2.json",
    "profile.json",
    "profile_head_trial.json",
)
RUNTIME_GATE_KEYS = (
    "operator_placement_confirmation",
    "operator_confirmation_timeout_s",
    "reobserve_each_release_action",
    "reobserve_before_predicted_release",
)
INITIAL_STATION_POSE = [
    0.6848583817481995,
    -0.15737058222293854,
    1.0582081079483032,
    0.6781594752852897,
    -0.025770269332748803,
    0.7344496249705866,
    -0.004400872625142878,
]


def load_worker():
    """Import the worker without requiring the offline test host to have paho."""
    paho = types.ModuleType("paho")
    mqtt_package = types.ModuleType("paho.mqtt")
    mqtt_client = types.ModuleType("paho.mqtt.client")
    paho.mqtt = mqtt_package
    mqtt_package.client = mqtt_client
    sys.modules.setdefault("paho", paho)
    sys.modules.setdefault("paho.mqtt", mqtt_package)
    sys.modules.setdefault("paho.mqtt.client", mqtt_client)

    name = "_autonomous_inference_worker_1017"
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "agi1_xichong_mqtt_worker.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class AutonomousInference1017Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles = {
            name: json.loads((ROOT / name).read_text()) for name in PROFILES
        }
        cls.worker = load_worker()

    def test_all_new_profiles_have_no_runtime_operator_gate(self):
        for name, profile in self.profiles.items():
            with self.subTest(profile=name):
                for key in RUNTIME_GATE_KEYS:
                    self.assertNotIn(key, profile)

    def test_operator_scene_metadata_and_initial_pose_are_preserved(self):
        for name, profile in self.profiles.items():
            with self.subTest(profile=name):
                self.assertEqual(profile["station_pose"], INITIAL_STATION_POSE)
                metadata = profile["operator_confirmation"]
                self.assertEqual(metadata["robot_id"], "G2A0104C300331")
                self.assertEqual(metadata["robot_host"], "10.20.17.77")
                self.assertIn("confirmed_at", metadata)
                self.assertIn("statement", metadata)
                self.assertIn("scope", metadata)

    def test_h4_freshness_and_rejection_limits_are_unchanged(self):
        profile = self.profiles["profile_h4x2.json"]
        self.assertEqual(profile["max_observation_age_ms"], 750)
        self.assertEqual(profile["max_planning_ms"], 500)
        self.assertEqual(profile["max_rejections"], 3)

    def test_verified_model_release_advances_directly_to_model_return(self):
        contract_path = ROOT / "runtime/agibot/tools/g2_continuous_contract.py"
        tree = ast.parse(contract_path.read_text())
        selected = [
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name in {"advance_workflow", "workflow_return_config"}
        ]
        namespace = {"math": math}
        exec(compile(ast.Module(body=selected, type_ignores=[]), contract_path, "exec"), namespace)
        advance_workflow = namespace["advance_workflow"]
        workflow_return_config = namespace["workflow_return_config"]

        profile = self.profiles["profile_h4x2.json"]
        reference = next(
            item
            for item in profile["placement_references"]
            if item["episode"] == profile["model_release_return_episode"]
        )
        workflow = advance_workflow(
            {"phase": "PLACEMENT", "release_reference": None},
            {"release_reference": reference, "gripper_targets": [0.0, -0.785]},
            -0.785,
        )
        self.assertEqual(workflow["phase"], "RETURNING")
        self.assertEqual(workflow["release_reference"], reference)
        return_profile = workflow_return_config(workflow, -0.785, profile)
        self.assertEqual(return_profile["task_kind"], "policy_return_open")
        self.assertEqual(return_profile["station_pose"], reference["return_pose"])

    def test_worker_accepts_autonomous_h4_profile(self):
        _, profile = self.worker.static_checks()
        self.assertEqual(profile, self.profiles["profile_h4x2.json"])

    def test_clean_exit_alone_never_reports_done(self):
        for return_code in (0, 2, -2):
            with self.subTest(return_code=return_code):
                self.assertEqual(
                    self.worker.terminal_task_status(return_code, None), "FAILED"
                )
        self.assertEqual(
            self.worker.terminal_task_status(0, {"task_completed": True}), "DONE"
        )

    def test_fast_completion_is_bound_to_task_checkpoint_and_execution_slot(self):
        from agibot.scripts import run_agi2_groot as launcher

        identity = {
            "model_path": "/home/huang/grr/g2_datasets/xichong_1017/checkpoint-5000",
            "checkpoint_files": {"model.safetensors": "a" * 64},
        }
        environment = {
            "AGI1_TASK_ID": "wxf-autonomous-proof",
            "AGI1_CHECKPOINT_IDENTITY_JSON": json.dumps(identity),
            "AGI1_EXECUTION_SLOT_ID": "0123456789ab",
        }
        result = {
            "status": "PASS_COUPLED_WORKFLOW_MODEL_STATIONARY",
            "task_completed": True,
            "error": None,
            "completed_windows": 7,
            "motion_calls_attempted": 7,
        }
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            launcher.os.environ, environment
        ):
            path = Path(directory) / "completed.json"
            self.assertTrue(launcher.publish_fast_completion(path, result))
            proof = self.worker.read_fast_completion(
                path,
                task_id=environment["AGI1_TASK_ID"],
                model_identity=identity,
                execution_slot_id=environment["AGI1_EXECUTION_SLOT_ID"],
            )
            self.assertEqual(proof["task_id"], environment["AGI1_TASK_ID"])
            self.assertEqual(proof["checkpoint_identity"], identity)
            self.assertEqual(
                proof["execution_slot_id"], environment["AGI1_EXECUTION_SLOT_ID"]
            )
            self.assertEqual(
                proof["acknowledgement"],
                "endpoint_verified_watchdog_clear_gdk_released",
            )
            self.assertNotIn("placement_verification", proof)
            for changed in (
                {"task_id": "wxf-other"},
                {"model_identity": {**identity, "model_path": "/old"}},
                {"execution_slot_id": "fedcba987654"},
            ):
                expected = {
                    "task_id": environment["AGI1_TASK_ID"],
                    "model_identity": identity,
                    "execution_slot_id": environment["AGI1_EXECUTION_SLOT_ID"],
                    **changed,
                }
                with self.subTest(changed=changed), self.assertRaisesRegex(
                    RuntimeError, "another task, checkpoint or execution slot"
                ):
                    self.worker.read_fast_completion(path, **expected)

    def test_fast_completion_rejects_nonterminal_robot_result(self):
        from agibot.scripts import run_agi2_groot as launcher

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "completed.json"
            for result in (
                {"status": "FAILED_CONTINUOUS", "task_completed": True},
                {"status": "PASS_COUPLED_WORKFLOW", "task_completed": False},
                {
                    "status": "PASS_COUPLED_WORKFLOW",
                    "task_completed": True,
                    "error": "watchdog did not exit cleanly",
                },
            ):
                with self.subTest(result=result):
                    self.assertFalse(launcher.publish_fast_completion(path, result))
                    self.assertFalse(path.exists())

    def test_prestart_accepts_only_inactive_prewarmed_executor(self):
        valid = {"status": "PREWARMED", "ready": False}
        self.assertIs(self.worker.validate_autonomous_prestart(valid), valid)
        for invalid in (
            {"status": "READY", "ready": True},
            {"status": "PREWARMED", "ready": True},
            {"status": "PREWARMED", "ready": False, "result": {}},
            {"status": "PREWARMED"},
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(
                RuntimeError, "health check"
            ):
                self.worker.validate_autonomous_prestart(invalid)

    def test_worker_has_no_operator_confirmation_runtime_protocol(self):
        source = (ROOT / "agi1_xichong_mqtt_worker.py").read_text()
        for token in (
            "OPERATOR_CONFIRM",
            "WAITING_OPERATOR_CONFIRMATION",
            "operator_confirmation_required",
            "operator_decisions",
            "placement_verification",
        ):
            with self.subTest(token=token):
                self.assertNotIn(token, source)


if __name__ == "__main__":
    unittest.main()
