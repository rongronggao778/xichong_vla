"""CPU regression tests for the 1017 checkpoint boundary; no robot or model calls."""

import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation


sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime"))
from agibot.tools.g2_xichong_policy_contract import (  # noqa: E402
    ACTION_CONFIGS,
    GRIPPER_NAME,
    KEYS,
    TASK_PROMPT,
    XichongPolicyContract,
)


def modality_fixture():
    return {
        name: {
            "modality_keys": keys.copy(),
            "delta_indices": list(range(16)) if name == "action" else [0],
            "action_configs": copy.deepcopy(ACTION_CONFIGS) if name == "action" else None,
        }
        for name, keys in KEYS.items()
    }


def action_fixture():
    return {
        "right_ee": np.zeros((1, 16, 6), dtype=np.float64),
        "right_gripper": np.full((1, 16, 1), -0.2),
    }


class XichongModelContractTests(unittest.TestCase):
    def setUp(self):
        self.contract = XichongPolicyContract()
        self.anchor = np.array([0.5, -0.2, 1.05, 0.0, 0.0, 0.0, 1.0])

    def test_training_modality_and_prompt(self):
        self.contract.validate_modality(modality_fixture())
        self.assertEqual(KEYS["state"], ["right_ee", "right_gripper"])
        self.assertIn("to xichuog placement target,", TASK_PROMPT)
        self.assertEqual(ACTION_CONFIGS[0]["rep"], "DELTA")

    def test_rejects_old_rot6d_contract(self):
        config = modality_fixture()
        config["state"]["modality_keys"][0] = "right_eef"
        with self.assertRaisesRegex(ValueError, "state keys/order"):
            self.contract.validate_modality(config)

    def test_accumulates_world_displacements_and_noncommuting_left_rotations(self):
        self.anchor[3:7] = Rotation.from_euler("z", 90, degrees=True).as_quat()
        action = action_fixture()
        action["right_ee"][0, 0] = [0.001, 0.002, 0.0, np.pi / 2, 0.0, 0.0]
        action["right_ee"][0, 1] = [0.0, 0.003, -0.001, 0.0, np.pi / 2, 0.0]
        action["right_gripper"][0, :2, 0] = [-0.01, -0.785]
        targets = self.contract.decode(action, self.anchor)
        np.testing.assert_allclose(targets[0, :3], [0.501, -0.198, 1.05], atol=1e-12)
        np.testing.assert_allclose(targets[1:, :3], [[0.501, -0.195, 1.049]] * 15)
        np.testing.assert_allclose(
            Rotation.from_quat(targets[0, 3:7]).as_matrix(),
            [[0, -1, 0], [0, 0, -1], [1, 0, 0]],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            Rotation.from_quat(targets[1, 3:7]).as_matrix(),
            [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
            atol=1e-12,
        )
        np.testing.assert_array_equal(targets[:2, 7], [-0.01, -0.785])

    def test_collector_sample_reconstructs_next_pose(self):
        # revision_0002/episode_000000, frame 50. Converter preserves this
        # next_delta action, including its base-frame rotation vector.
        anchor = [
            0.708983302116394, -0.1718410849571228, 1.0778628587722778,
            0.6516329646110535, 0.018305715173482895, 0.7582511901855469,
            0.00972413457930088,
        ]
        delta = [
            0.0023159384727478027, -0.00018687546253204346, 8.58306884765625e-06,
            -0.0023432793095707893, 0.0022610388696193695, 0.00392893236130476,
        ]
        expected = [
            0.7112992405891418, -0.17202796041965485, 1.0778714418411255,
            0.6524406671524048, 0.020485153421759605, 0.7575096487998962,
            0.008977328427135944,
        ]
        action = action_fixture()
        action["right_ee"][0, 0] = delta
        target = self.contract.decode(action, anchor)[0]
        np.testing.assert_allclose(target[:3], expected[:3], atol=1e-12)
        error = (
            Rotation.from_quat(target[3:7]).inv() * Rotation.from_quat(expected[3:7])
        ).magnitude()
        self.assertLess(error, 1e-8)

    def test_each_call_requires_its_own_anchor(self):
        action = action_fixture()
        action["right_ee"][0, :, 0] = 0.001
        first = self.contract.decode(action, self.anchor)
        other_anchor = self.anchor.copy()
        other_anchor[:3] += [0.1, 0.2, 0.3]
        second = self.contract.decode(action, other_anchor)
        np.testing.assert_allclose(second[:, :3] - first[:, :3], [[0.1, 0.2, 0.3]] * 16)
        np.testing.assert_allclose(self.contract.decode(action, self.anchor), first)
        with self.assertRaises(TypeError):
            self.contract.decode(action)
        for bad in (None, np.zeros(7), [0, 0, 0, 0, 0, 0, np.nan], np.zeros(8)):
            with self.subTest(anchor=bad), self.assertRaises(ValueError):
                self.contract.decode(action, bad)

    def test_preserves_quaternion_sign_continuity_and_raw_gripper(self):
        self.anchor[3:7] *= -1
        action = action_fixture()
        action["right_gripper"][:] = -0.9
        targets = self.contract.decode(action, self.anchor)
        np.testing.assert_allclose(targets[:, 3:7], [self.anchor[3:7]] * 16)
        np.testing.assert_array_equal(targets[:, 7], [-0.9] * 16)

    def test_rejects_wrong_shapes_old_keys_and_nonfinite_actions(self):
        for dimensions in ((1, 16, 9), (16, 6), (2, 16, 6), (1, 15, 6)):
            action = action_fixture()
            action["right_ee"] = np.zeros(dimensions)
            with self.subTest(shape=dimensions), self.assertRaises(ValueError):
                self.contract.decode(action, self.anchor)
        action = action_fixture()
        action["right_ee"][0, 0, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.contract.decode(action, self.anchor)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            self.contract.decode({"right_eef": np.zeros((1, 16, 9))}, self.anchor)

    def test_observation_is_7d_xyzw_with_training_text_and_unchanged_images(self):
        metadata = dict(
            robot_id=self.contract.robot_id,
            source_pose_frame="base_link",
            training_pose_frame_label="base_link_tf",
            right_ee_frame="arm_r_end_link",
            quaternion_order="xyzw",
            gripper_joint_name=GRIPPER_NAME,
            gripper_feedback_encoding="native_radians",
            model_input_jpeg_quality=98,
            control_api_exposed=False,
            live_execution_enabled=False,
            motor_commands_sent=0,
            maximum_state_camera_skew_ms=10,
            camera_skew_ms=5,
            sensor_age_at_capture_end_ms=20,
            right_eef_xyz_quaternion_xyzw=self.anchor,
            right_gripper={"training_position": -0.1},
        )
        head = np.zeros((480, 640, 3), dtype=np.uint8)
        wrist = np.full_like(head, 123)
        snapshot = SimpleNamespace(metadata=metadata, head_color_rgb=head, hand_right_rgb=wrist)
        observation = self.contract.observation(snapshot)
        self.assertEqual(set(observation["state"]), {"right_ee", "right_gripper"})
        self.assertEqual(observation["state"]["right_ee"].shape, (1, 1, 7))
        np.testing.assert_allclose(observation["state"]["right_ee"][0, 0], self.anchor)
        np.testing.assert_array_equal(observation["video"]["hand_right"][0, 0], wrist)
        self.assertEqual(
            observation["language"]["annotation.human.task_description"], [[TASK_PROMPT]]
        )

    def test_checkpoint_validates_statistics_dimensions(self):
        config = dict(
            modality_configs={"new_embodiment": modality_fixture()},
            use_relative_action=True,
            use_percentiles=True,
            use_mean_std=False,
        )
        statistics = {
            group: {
                key: {name: [0.0] * dim for name in ("min", "max", "mean", "std", "q01", "q99")}
                for key, dim in dimensions.items()
            }
            for group, dimensions in {
                "state": {"right_ee": 7, "right_gripper": 1},
                "action": {"right_ee": 6, "right_gripper": 1},
            }.items()
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "processor_config.json").write_text(json.dumps({"processor_kwargs": config}))
            stats_file = root / "statistics.json"
            stats_file.write_text(json.dumps({"new_embodiment": statistics}))
            (root / "embodiment_id.json").write_text(json.dumps({"new_embodiment": 10}))
            self.assertEqual(
                self.contract.validate_checkpoint(root)["policy_output"],
                "physical_next_delta_xyz_rotvec",
            )
            statistics["action"]["right_ee"]["q01"] = [0.0] * 9
            stats_file.write_text(json.dumps({"new_embodiment": statistics}))
            with self.assertRaisesRegex(ValueError, "action.right_ee.q01"):
                self.contract.validate_checkpoint(root)


if __name__ == "__main__":
    unittest.main()
