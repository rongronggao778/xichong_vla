"""Model 1030 boundary: three RGB views, raw dual-arm state, right-arm execution."""

import json
from pathlib import Path

import numpy as np

from agibot.tools.g2_xichong_policy_contract import (
    XichongPolicyContract as LegacyContract,
    plain,
    source_pose,
)


TASK_PROMPT = "右臂将已夹持的工件移动到 xichong 工位的目标放置位置，张开夹爪释放工件，再撤回到安全位置；左臂保持不动。"
KEYS = {
    "video": ["head_color", "hand_left", "hand_right"],
    "state": ["left_pose", "left_gripper", "right_pose", "right_gripper"],
    "action": ["left_delta", "left_gripper", "right_delta", "right_gripper"],
    "language": ["annotation.human.task_description"],
}
ACTION_CONFIGS = [
    {"rep": "DELTA", "type": "EEF", "format": "XYZ_ROTVEC", "state_key": None},
    {"rep": "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT", "state_key": None},
] * 2


def build_observation(head, left, right, left_pose, left_gripper, right_pose, right_gripper):
    video = {}
    for name, image in zip(KEYS["video"], (head, left, right), strict=True):
        image = np.asarray(image)
        if image.dtype != np.uint8 or image.shape != (480, 640, 3):
            raise ValueError(f"{name} requires 640x480 uint8 RGB, got {image.shape}/{image.dtype}")
        video[name] = np.ascontiguousarray(image)[None, None, ...]
    state = {}
    for side, pose, gripper in (
        ("left", left_pose, left_gripper), ("right", right_pose, right_gripper)
    ):
        state[f"{side}_pose"] = source_pose(pose).astype(np.float32)[None, None, ...]
        if not np.isfinite(gripper):
            raise ValueError(f"{side} gripper is non-finite")
        state[f"{side}_gripper"] = np.asarray([[[gripper]]], dtype=np.float32)
    return {
        "video": video,
        "state": state,
        "language": {KEYS["language"][0]: [[TASK_PROMPT]]},
    }


class XichongPolicyContract(LegacyContract):
    def validate_modality(self, modality):
        config = plain(modality)
        if set(config) != set(KEYS):
            raise ValueError("model_1030 modality groups mismatch")
        for name, keys in KEYS.items():
            expected = list(range(self.horizon)) if name == "action" else [0]
            if config[name]["modality_keys"] != keys or config[name]["delta_indices"] != expected:
                raise ValueError(f"model_1030 {name} keys/order/time indices mismatch")
        if config["action"]["action_configs"] != ACTION_CONFIGS:
            raise ValueError("model_1030 action representation mismatch")

    def validate_checkpoint(self, model_path: Path):
        model_path = Path(model_path)
        processor = json.loads((model_path / "processor_config.json").read_text())["processor_kwargs"]
        self.validate_modality(processor["modality_configs"]["new_embodiment"])
        for key, expected in {
            "use_relative_action": False, "use_percentiles": False, "use_mean_std": False,
            "shortest_image_edge": 480, "crop_fraction": 1.0,
        }.items():
            if processor.get(key) != expected:
                raise ValueError(f"model_1030 processor {key} mismatch")
        statistics = json.loads((model_path / "statistics.json").read_text())["new_embodiment"]
        dimensions = {
            "state": {"left_pose": 7, "left_gripper": 1, "right_pose": 7, "right_gripper": 1},
            "action": {"left_delta": 6, "left_gripper": 1, "right_delta": 6, "right_gripper": 1},
        }
        for group, fields in dimensions.items():
            if set(statistics[group]) != set(fields):
                raise ValueError(f"model_1030 {group} statistics keys mismatch")
            for key, size in fields.items():
                for statistic in ("min", "max", "mean", "std", "q01", "q99"):
                    values = np.asarray(statistics[group][key][statistic], dtype=float)
                    if values.shape != (size,) or not np.isfinite(values).all():
                        raise ValueError(f"model_1030 {group}.{key}.{statistic} mismatch")
        if json.loads((model_path / "embodiment_id.json").read_text()).get("new_embodiment") != 10:
            raise ValueError("model_1030 embodiment ID mismatch")
        contract = json.loads((model_path / "data_contract.json").read_text())
        if (
            contract["robot"] != self.robot_id or contract["state"]["size"] != 16
            or contract["action"]["size"] != 14 or contract["action"]["horizon"] != self.horizon
            or contract["cameras"]["ordered_keys"] != KEYS["video"]
            or contract["training_language"] != TASK_PROMPT
            or (model_path / "task_description.txt").read_text().strip() != TASK_PROMPT
        ):
            raise ValueError("model_1030 delivered data/task contract mismatch")
        return {
            "model_path": str(model_path.resolve()), "model_version": "1030",
            "use_relative_action": False, "use_percentiles": False,
            "shortest_image_edge": 480, "crop_fraction": 1.0,
            "policy_output": "physical_next_delta_xyz_rotvec",
            "state_format": "dual_arm_xyz_quaternion_xyzw", "state_dimensions": 16,
            "action_dimensions": 14, "cameras": KEYS["video"],
            "delta_rotation_frame": "base_link_left_multiply", "training_hz": self.training_hz,
            "execution_arm": "right", "left_arm": "observation_only",
        }

    def validate_bridge(self, metadata):
        super().validate_bridge(metadata)
        if (
            metadata.get("cameras") != KEYS["video"]
            or metadata.get("left_ee_frame") != "arm_l_end_link"
            or metadata.get("left_gripper_joint_name") != "idx31_gripper_l_inner_joint1"
        ):
            raise ValueError("model_1030 requires three-camera, dual-arm observation bridge")

    def observation(self, snapshot):
        metadata = snapshot.metadata
        # Retain the commissioned clock/synchronization validation, then replace
        # the legacy two-view payload with the delivered model's full input.
        super().observation(snapshot)
        return build_observation(
            snapshot.head_color_rgb, snapshot.hand_left_rgb, snapshot.hand_right_rgb,
            metadata["left_eef_xyz_quaternion_xyzw"], metadata["left_gripper"]["training_position"],
            metadata["right_eef_xyz_quaternion_xyzw"], metadata["right_gripper"]["training_position"],
        )

    def decode(self, action, source_pose_xyz_xyzw):
        if set(action) != set(KEYS["action"]):
            raise ValueError("model_1030 action keys mismatch")
        nonfinite_details = []
        for key, size in (("left_delta", 6), ("left_gripper", 1), ("right_delta", 6), ("right_gripper", 1)):
            value = np.asarray(action[key], dtype=float)
            expected_shape = (1, self.horizon, size)
            if value.shape != expected_shape:
                raise ValueError(
                    f"model_1030 {key} shape mismatch: expected {expected_shape}, got {value.shape}"
                )
            invalid = ~np.isfinite(value)
            if invalid.any():
                nonfinite_details.append(
                    f"{key}: NaN={np.count_nonzero(np.isnan(value))}, "
                    f"Inf={np.count_nonzero(np.isinf(value))}, "
                    f"first_invalid_indices={np.argwhere(invalid)[:3].tolist()}"
                )
        if nonfinite_details:
            raise ValueError(
                "model_1030 action contains non-finite values: " + "; ".join(nonfinite_details)
            )
        # Both poses are inputs, but this trained task holds the left arm fixed.
        # Only right-arm outputs reach the existing executor. Integrating adjacent
        # DELTA rows into target poses does not re-apply relative normalization.
        return super().decode(
            {"right_ee": action["right_delta"], "right_gripper": action["right_gripper"]},
            source_pose_xyz_xyzw,
        )
