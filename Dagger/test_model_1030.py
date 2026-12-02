"""Offline regression for model 1030; fake sensors only, no robot/GPU/MQTT."""

from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "runtime"), str(HERE / "runtime/agibot/tools")]
from agibot.robot.g2_groot_right_observation_bridge import G2RightObservationSource
from agibot.tools.g2_groot_live_observation_client import _snapshot_from_packet
from agibot.tools.g2_xichong_policy_contract_1030 import (
    ACTION_CONFIGS, KEYS, TASK_PROMPT, XichongPolicyContract, build_observation,
)


def modality():
    return {name: {"modality_keys": keys.copy(),
                   "delta_indices": list(range(16)) if name == "action" else [0],
                   "action_configs": copy.deepcopy(ACTION_CONFIGS) if name == "action" else None}
            for name, keys in KEYS.items()}


def actions():
    return {key: np.zeros((1, 16, 6 if "delta" in key else 1)) for key in KEYS["action"]}


class Model1030Tests(unittest.TestCase):
    def test_modality_uses_all_three_views_and_full_state(self):
        contract = XichongPolicyContract()
        contract.validate_modality(modality())
        bad = modality()
        bad["video"]["modality_keys"] = ["head_color", "hand_right"]
        with self.assertRaises(ValueError):
            contract.validate_modality(bad)

    def test_input_order_and_exact_chinese_prompt(self):
        images = [np.full((480, 640, 3), value, np.uint8) for value in (10, 20, 30)]
        left = [0.1, 0.2, 0.3, 0, 0, 0, 1]
        right = [0.5, -0.2, 1.1, 0, 0, 0, -1]
        result = build_observation(*images, left, -0.7, right, -0.02)
        self.assertEqual(list(result["video"]), KEYS["video"])
        self.assertEqual(list(result["state"]), KEYS["state"])
        np.testing.assert_allclose(result["state"]["left_pose"][0, 0], left)
        np.testing.assert_allclose(result["state"]["right_pose"][0, 0], right)
        self.assertEqual(int(result["video"]["hand_left"][0, 0, 0, 0, 0]), 20)
        self.assertEqual(result["language"][KEYS["language"][0]], [[TASK_PROMPT]])

    def test_right_delta_integration_and_raw_gripper_left_outputs_are_not_executed(self):
        contract = XichongPolicyContract()
        action = actions()
        action["left_delta"][:] = 99  # Never converted into a left-arm command.
        action["right_delta"][0, 0] = [0.001, 0.002, 0, np.pi / 2, 0, 0]
        action["right_delta"][0, 1] = [0, 0.003, -0.001, 0, np.pi / 2, 0]
        action["right_gripper"][0, :2, 0] = [-0.01, -0.785]
        anchor = np.r_[0.5, -0.2, 1.05, Rotation.from_euler("z", 90, degrees=True).as_quat()]
        result = contract.decode(action, anchor)
        self.assertEqual(result.shape, (16, 8))
        np.testing.assert_allclose(result[0, :3], [0.501, -0.198, 1.05])
        np.testing.assert_allclose(result[1, :3], [0.501, -0.195, 1.049])
        np.testing.assert_allclose(Rotation.from_quat(result[1, 3:7]).as_matrix(),
                                   [[1, 0, 0], [0, 0, -1], [0, 1, 0]], atol=1e-12)
        np.testing.assert_allclose(result[:2, 7], [-0.01, -0.785])

    def test_malformed_outputs_are_rejected_before_conversion(self):
        contract = XichongPolicyContract()
        anchor = [0, 0, 0, 0, 0, 0, 1]
        for key in KEYS["action"]:
            bad = actions()
            bad[key] = np.full((1, 15, 1), np.nan)
            with self.subTest(key=key), self.assertRaises(ValueError):
                contract.decode(bad, anchor)

    def test_fake_three_camera_snapshot_roundtrip_uses_real_left_sensor_data(self):
        source = object.__new__(G2RightObservationSource)
        source.include_left_observation = True
        source.timeout_ms = 500
        source.max_camera_skew_ms = source.max_state_camera_skew_ms = 50
        source.model_input_jpeg_quality = 98
        source.gripper_joint_name = "idx71_gripper_r_inner_joint1"
        source.gripper_feedback_encoding = "native_radians"
        source.snapshot_count = 0
        source.robot_id = "G2A0104C300331"
        timestamp = 10_000_000_000
        source.clock = SimpleNamespace(domain="fake_phc", now_ns=lambda: timestamp + 50_000_000)
        source.gdk = SimpleNamespace(CameraType=SimpleNamespace(
            kHeadColor="head", kHandLeftColor="left", kHandRightColor="right"))
        colors = {"head": (10, 20, 30), "left": (50, 100, 150), "right": (70, 80, 90)}
        calls = []

        def camera(kind, anchor, timeout):
            calls.append(kind)
            bgr = np.full((480, 640, 3), colors[kind], dtype=np.uint8)
            ok, encoded = cv2.imencode(".jpg", bgr)
            self.assertTrue(ok)
            return SimpleNamespace(data=encoded.tobytes(), width=640, height=480,
                                   timestamp_ns=timestamp, encoding="JPEG", color_format="BGR", bit_depth=8)

        source.camera = SimpleNamespace(get_nearest_image=camera)
        source._right_pose = lambda: ([0.5, -0.2, 1.1, 0, 0, 0, 1], timestamp)
        source._left_pose = lambda: ([0.1, 0.2, 0.3, 0, 0, 0, 1], timestamp)
        source._right_joint_health = lambda: {"timestamp": timestamp}
        source._right_gripper = lambda: {"training_position": -0.01}
        source._left_gripper = lambda: {"training_position": -0.7}
        for method in ("_right_body_health", "_motion_control_health", "_collision_protection"):
            setattr(source, method, lambda: {})
        with ThreadPoolExecutor(max_workers=3) as pool:
            source.image_executor = pool
            header, blobs = source.snapshot()
        self.assertEqual(calls, ["head", "right", "left"])
        self.assertEqual([r["name"] for r in header["images"]], KEYS["video"])
        self.assertEqual(len(blobs), 3)
        snapshot = _snapshot_from_packet(header, blobs)
        result = XichongPolicyContract().observation(snapshot)
        np.testing.assert_allclose(result["video"]["hand_left"][0, 0, 0, 0], [150, 100, 50], atol=3)
        np.testing.assert_allclose(result["state"]["left_gripper"], [[[-0.7]]])

    def test_selected_checkpoint_metadata(self):
        config = json.loads((HERE / "config.json").read_text())
        self.assertTrue(config["model_path"].endswith("/model_1030"))
        result = XichongPolicyContract().validate_checkpoint(Path(config["model_path"]))
        self.assertEqual(result["state_dimensions"], 16)
        self.assertFalse(result["use_relative_action"])
        self.assertEqual(result["shortest_image_edge"], 480)

    def test_sdpa_runtime_view_preserves_delivered_processor_and_statistics(self):
        from agibot.tools.g2_xichong_checkpoint_runtime import prepare_runtime_checkpoint
        source = Path(json.loads((HERE / "config.json").read_text())["model_path"])
        original = (source / "config.json").read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            backbone = Path(directory) / "backbone"
            backbone.mkdir()
            view = prepare_runtime_checkpoint(source, Path(directory) / "runtime", backbone_path=backbone,
                                              use_flash_attention=False)
            config = json.loads((view / "config.json").read_text())
            self.assertFalse(config["use_flash_attention"])
            expected = json.loads(original)
            expected.update(model_name=str(backbone), use_flash_attention=False)
            self.assertEqual(config, expected)
            processor = json.loads((view / "processor_config.json").read_text())["processor_kwargs"]
            self.assertEqual(processor["shortest_image_edge"], 480)
            self.assertEqual(processor["crop_fraction"], 1.0)
            self.assertFalse(processor["use_relative_action"])
            self.assertEqual((view / "statistics.json").resolve(), source / "statistics.json")
        self.assertEqual((source / "config.json").read_bytes(), original)

    def test_deploy_links_resolve_to_this_version(self):
        deploy = HERE / "runtime/agibot/deploy/agi2_groot_n17"
        self.assertEqual((deploy / "config.json").resolve(), HERE / "config.json")
        for name in ("continuous_profile.json", "coupled_workflow_profile.json"):
            self.assertEqual((deploy / name).resolve(), HERE / "profile.json")


if __name__ == "__main__":
    unittest.main()
