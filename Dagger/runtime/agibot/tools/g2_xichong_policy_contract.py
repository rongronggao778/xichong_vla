"""Validated AGI1/GR00T boundary. Pure data conversion; no robot control API."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from agibot.tools.g2_gr00t_shadow_adapter import build_policy_observation
import numpy as np
from scipy.spatial.transform import Rotation


ROBOT_ID = "G2A0104C300331"
GRIPPER_NAME = "idx71_gripper_r_inner_joint1"
TASK_PROMPT = (
    "The right arm moves the gripped workpiece to xichuog placement target, "
    "opens the right gripper to release the workpiece, then retracts the right arm "
    "to a safe pose."
)
KEYS = {
    "video": ["head_color", "hand_right"],
    "state": ["right_ee", "right_gripper"],
    "action": ["right_ee", "right_gripper"],
    "language": ["annotation.human.task_description"],
}
ACTION_CONFIGS = [
    {"rep": "DELTA", "type": "NON_EEF", "format": "DEFAULT", "state_key": None},
    {"rep": "ABSOLUTE", "type": "NON_EEF", "format": "DEFAULT", "state_key": None},
]


def plain(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return plain(value.model_dump())
    if hasattr(value, "__dataclass_fields__"):
        return {k: plain(getattr(value, k)) for k in value.__dataclass_fields__}
    if hasattr(value, "value"):
        # Checkpoint JSON saves enum names; the wire client reconstructs Enums.
        return value.name
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def source_pose(value: Any) -> np.ndarray:
    """Validate an explicit snapshot anchor, preserving its XYZW sign."""
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("source pose must be finite XYZ + XYZW with shape (7,)")
    pose = pose.copy()
    norm = float(np.linalg.norm(pose[3:7]))
    if norm < 1e-8:
        raise ValueError("source pose quaternion norm is zero")
    pose[3:7] /= norm
    return pose


@dataclass(frozen=True)
class XichongPolicyContract:
    robot_id: str = ROBOT_ID
    horizon: int = 16
    training_hz: float = 10.0
    jpeg_quality: int = 98

    def validate_modality(self, modality: dict[str, Any]) -> None:
        config = plain(modality)
        if set(config) != set(KEYS):
            raise ValueError("policy modality groups do not match this checkpoint")
        for name, keys in KEYS.items():
            if config[name]["modality_keys"] != keys:
                raise ValueError(f"{name} keys/order mismatch")
            expected = list(range(self.horizon)) if name == "action" else [0]
            if config[name]["delta_indices"] != expected:
                raise ValueError(f"{name} time indices/horizon mismatch")
        if config["action"]["action_configs"] != ACTION_CONFIGS:
            raise ValueError("policy action representation mismatch")

    def validate_checkpoint(self, model_path: Path) -> dict[str, Any]:
        config = json.loads((model_path / "processor_config.json").read_text())["processor_kwargs"]
        self.validate_modality(config["modality_configs"]["new_embodiment"])
        if config["use_relative_action"] is not True:
            raise ValueError("checkpoint use_relative_action flag mismatch")
        if config["use_percentiles"] is not True or config["use_mean_std"] is not False:
            raise ValueError("checkpoint normalization mode mismatch")
        statistics = json.loads((model_path / "statistics.json").read_text())["new_embodiment"]
        for group, dimensions in {
            "state": {"right_ee": 7, "right_gripper": 1},
            "action": {"right_ee": 6, "right_gripper": 1},
        }.items():
            if set(statistics[group]) != set(dimensions):
                raise ValueError(f"checkpoint {group} statistics keys mismatch")
            for key, dimension in dimensions.items():
                for name in ("min", "max", "mean", "std", "q01", "q99"):
                    values = np.asarray(statistics[group][key][name], dtype=np.float64)
                    if values.shape != (dimension,) or not np.isfinite(values).all():
                        raise ValueError(f"checkpoint {group}.{key}.{name} dimension/value mismatch")
        embodiment_ids = json.loads((model_path / "embodiment_id.json").read_text())
        if embodiment_ids.get("new_embodiment") != 10:
            raise ValueError("checkpoint new_embodiment ID mismatch")
        return {
            "model_path": str(model_path.resolve()),
            "use_relative_action": True,
            # GR00T only converts RELATIVE actions to absolute. DELTA outputs
            # remain denormalized per-frame increments despite the global flag.
            "policy_output": "physical_next_delta_xyz_rotvec",
            "state_format": "xyz_quaternion_xyzw",
            "delta_rotation_frame": "base_link_left_multiply",
            "training_hz": self.training_hz,
        }

    def validate_bridge(self, metadata: dict[str, Any]) -> None:
        expected = {
            "robot_id": self.robot_id,
            "source_pose_frame": "base_link",
            "training_pose_frame_label": "base_link_tf",
            "right_ee_frame": "arm_r_end_link",
            "quaternion_order": "xyzw",
            "gripper_joint_name": GRIPPER_NAME,
            "gripper_feedback_encoding": "native_radians",
            "model_input_jpeg_quality": self.jpeg_quality,
            "control_api_exposed": False,
            "live_execution_enabled": False,
            "motor_commands_sent": 0,
        }
        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(f"bridge {key}: expected {value!r}, got {metadata.get(key)!r}")

    def observation(self, snapshot: Any) -> dict[str, Any]:
        metadata = snapshot.metadata
        self.validate_bridge(metadata)
        for key in ("maximum_state_camera_skew_ms", "camera_skew_ms"):
            skew = float(metadata[key])
            if not np.isfinite(skew) or not 0 <= skew <= 50:
                raise ValueError("unsynchronized observation")
        age = float(metadata["sensor_age_at_capture_end_ms"])
        if not np.isfinite(age) or not 0 <= age <= 500:
            raise ValueError(f"stale observation or incompatible robot sensor clock: {age} ms")
        observation = build_policy_observation(
            snapshot.head_color_rgb,
            snapshot.hand_right_rgb,
            metadata["right_eef_xyz_quaternion_xyzw"],
            metadata["right_gripper"]["training_position"],
            TASK_PROMPT,
        )
        # Reuse shared image/gripper validation, keeping the older Rot6D adapter
        # unchanged for other deployments. This checkpoint consumes raw XYZW.
        observation["state"] = {
            "right_ee": source_pose(metadata["right_eef_xyz_quaternion_xyzw"])
            .astype(np.float32)[None, None, ...],
            "right_gripper": observation["state"]["right_gripper"],
        }
        return observation

    def decode(self, action: dict[str, Any], source_pose_xyz_xyzw: Any) -> np.ndarray:
        """Accumulate physical next-frame deltas from this inference's snapshot.

        The training converter preserves collector ``next_delta`` actions:
        p_next = p + dp; R_next = Exp(dr) * R. Each row advances the previous
        target, with rotation increments in base-link coordinates. No anchor
        is retained between calls. Gripper predictions remain absolute/raw.
        """
        if set(action) != {"right_ee", "right_gripper"}:
            raise ValueError("unexpected policy action keys")
        anchor = source_pose(source_pose_xyz_xyzw)
        eef = np.asarray(action["right_ee"], dtype=np.float64)
        grip = np.asarray(action["right_gripper"], dtype=np.float64)
        if eef.shape != (1, self.horizon, 6) or grip.shape != (1, self.horizon, 1):
            raise ValueError(f"action shapes mismatch: {eef.shape}, {grip.shape}")
        if not np.isfinite(eef).all() or not np.isfinite(grip).all():
            raise ValueError("non-finite policy action")
        targets = np.empty((self.horizon, 8), dtype=np.float64)
        position = anchor[:3].copy()
        rotation = Rotation.from_quat(anchor[3:7])
        previous_quaternion = anchor[3:7]
        for index, step in enumerate(eef[0]):
            position += step[:3]
            rotation = Rotation.from_rotvec(step[3:6]) * rotation
            quaternion = rotation.as_quat()
            if np.dot(previous_quaternion, quaternion) < 0:
                quaternion *= -1
            targets[index] = np.r_[position, quaternion, grip[0, index, 0]]
            previous_quaternion = quaternion
        return targets

    def target_preview(self, targets: np.ndarray) -> list[dict[str, Any]]:
        previews = []
        for index, row in enumerate(targets):
            previews.append(
                {
                    "prediction_index": index,
                    "nominal_target_time_s": (index + 1) / self.training_hz,
                    "planning_target": {
                        "group_id": 3,
                        "target_type": 0,
                        "target_frame": "arm_r_end_link",
                        "base_frame": "base_link",
                        "target_pose": {
                            "position": dict(zip("xyz", row[:3].tolist(), strict=True)),
                            "orientation": dict(zip("xyzw", row[3:7].tolist(), strict=True)),
                        },
                    },
                    "right_gripper_radians_unclipped": float(row[7]),
                    "gripper_in_demonstrated_range": bool(-0.785 <= row[7] <= 0),
                    "execution_authorized": False,
                }
            )
        return previews
