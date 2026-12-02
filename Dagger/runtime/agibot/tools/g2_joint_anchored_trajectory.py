#!/usr/bin/env python3
"""G2 right-arm Cartesian-to-joint adapter for PI0.5 action trajectories.

PI0.5 predicts Cartesian end-effector deltas.  The G2 pose controller resolves
those targets with a relaxed, redundant IK and does not expose a null-space
joint reference.  This module instead solves each bounded Cartesian waypoint
around the latest measured joint state and returns ABS_JOINT trajectory points.

It contains no DDS publisher and cannot move the robot by itself.  A Bridge
must still apply its latch, workspace, collision-envelope and tracking guards
before publishing the resulting points through ``/wbc/model_predict``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pinocchio as pin


DEFAULT_G2_URDF = Path(
    "/home/agi/app/share/genie_robot_description/urdf/"
    "G2_t2_crsB/model.urdf"
)
RIGHT_EE_FRAME = "arm_r_end_link"
RIGHT_ARM_JOINT_NAMES = (
    "idx61_arm_r_joint1",
    "idx62_arm_r_joint2",
    "idx63_arm_r_joint3",
    "idx64_arm_r_joint4",
    "idx65_arm_r_joint5",
    "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
)

# Active limits from motion-control/configuration/robot/G2_t2_crsB/model/
# right_arm.yaml.  These are the controller's IK range, not the wider physical
# URDF range.  Staying inside this range avoids crossing a limit merely because
# the external IK no longer uses the controller's relaxed limit penalty.
RIGHT_ARM_IK_LOWER = np.asarray(
    [-2.35, -2.0595, 0.17, -2.35, -3.0718, -1.0123, -1.5359],
    dtype=np.float64,
)
RIGHT_ARM_IK_UPPER = np.asarray(
    [1.0, 1.0, 2.96, 0.0, 3.0718, 1.0123, 1.5359],
    dtype=np.float64,
)


@dataclass(frozen=True)
class IKSolveDiagnostics:
    waypoint_index: int
    iterations: int
    position_error_m: float
    rotation_error_rad: float
    joint_step_norm_rad: float
    joint_step_max_abs_rad: float
    minimum_limit_margin_rad: float


@dataclass(frozen=True)
class IKTrajectory:
    joint_names: tuple[str, ...]
    points: tuple[tuple[float, ...], ...]
    diagnostics: tuple[IKSolveDiagnostics, ...]
    initial_fk_position_error_m: float
    initial_fk_rotation_error_rad: float

    def as_dict(self) -> dict:
        return {
            "joint_names": list(self.joint_names),
            "points": [list(point) for point in self.points],
            "diagnostics": [asdict(item) for item in self.diagnostics],
            "initial_fk_position_error_m": self.initial_fk_position_error_m,
            "initial_fk_rotation_error_rad": self.initial_fk_rotation_error_rad,
        }


def normalize_quaternion_xyzw(value: Sequence[float]) -> np.ndarray:
    quaternion = np.asarray(value, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError("quaternion must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm < 1e-12:
        raise ValueError("zero-norm quaternion")
    return quaternion / norm


def quaternion_to_rotation(value: Sequence[float]) -> np.ndarray:
    x, y, z, w = normalize_quaternion_xyzw(value)
    return pin.Quaternion(float(w), float(x), float(y), float(z)).matrix()


def rotation_angle(rotation: np.ndarray) -> float:
    return float(np.linalg.norm(pin.log3(rotation)))


def pose7_to_se3(value: Sequence[float]) -> pin.SE3:
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (7,) or not np.all(np.isfinite(pose)):
        raise ValueError("pose must be [x,y,z,qx,qy,qz,qw] with finite values")
    return pin.SE3(quaternion_to_rotation(pose[3:7]), pose[:3])


class G2RightArmJointAnchoredIK:
    """Solve nearby right-arm joint targets while preserving the live branch."""

    def __init__(
        self,
        urdf: Path | str = DEFAULT_G2_URDF,
        *,
        damping: float = 1e-7,
        position_tolerance_m: float = 1e-4,
        rotation_tolerance_rad: float = 2e-4,
        maximum_iterations: int = 50,
        maximum_iteration_step_rad: float = 0.03,
        maximum_waypoint_joint_step_rad: float = 0.08,
        initial_fk_position_tolerance_m: float = 5e-4,
        initial_fk_rotation_tolerance_rad: float = 2e-3,
    ) -> None:
        self.urdf = Path(urdf)
        if not self.urdf.is_file():
            raise FileNotFoundError(self.urdf)
        if damping <= 0:
            raise ValueError("damping must be positive")
        self.model = pin.buildModelFromUrdf(str(self.urdf))
        self.data = self.model.createData()
        if not self.model.existFrame(RIGHT_EE_FRAME):
            raise RuntimeError(f"URDF is missing frame {RIGHT_EE_FRAME!r}")
        self.frame_id = self.model.getFrameId(RIGHT_EE_FRAME)
        self.damping = float(damping)
        self.position_tolerance_m = float(position_tolerance_m)
        self.rotation_tolerance_rad = float(rotation_tolerance_rad)
        self.maximum_iterations = int(maximum_iterations)
        self.maximum_iteration_step_rad = float(maximum_iteration_step_rad)
        self.maximum_waypoint_joint_step_rad = float(
            maximum_waypoint_joint_step_rad
        )
        self.initial_fk_position_tolerance_m = float(
            initial_fk_position_tolerance_m
        )
        self.initial_fk_rotation_tolerance_rad = float(
            initial_fk_rotation_tolerance_rad
        )

        q_indices: list[int] = []
        v_indices: list[int] = []
        for name in RIGHT_ARM_JOINT_NAMES:
            joint_id = self.model.getJointId(name)
            if joint_id == 0:
                raise RuntimeError(f"URDF is missing joint {name!r}")
            joint = self.model.joints[joint_id]
            if joint.nq != 1 or joint.nv != 1:
                raise RuntimeError(f"joint {name!r} is not scalar revolute")
            q_indices.append(int(joint.idx_q))
            v_indices.append(int(joint.idx_v))
        self.right_q_indices = np.asarray(q_indices, dtype=np.int64)
        self.right_v_indices = np.asarray(v_indices, dtype=np.int64)

    def configuration_from_named_state(
        self, joint_positions: Mapping[str, float]
    ) -> np.ndarray:
        """Build a full fixed-base model configuration from live GDK joints."""
        q = pin.neutral(self.model)
        model_names = set(self.model.names)
        for name, value in joint_positions.items():
            if name not in model_names:
                continue
            joint_id = self.model.getJointId(name)
            joint = self.model.joints[joint_id]
            if joint.nq != 1:
                continue
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"joint {name!r} is non-finite")
            q[joint.idx_q] = number
        missing = [name for name in RIGHT_ARM_JOINT_NAMES if name not in joint_positions]
        if missing:
            raise RuntimeError(f"live state is missing right-arm joints: {missing}")
        return q

    def _forward(self, q: np.ndarray) -> pin.SE3:
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return self.data.oMf[self.frame_id].copy()

    def _error_world(
        self, current: pin.SE3, target: pin.SE3
    ) -> tuple[np.ndarray, float, float]:
        translation = target.translation - current.translation
        # LOCAL_WORLD_ALIGNED angular velocities left-multiply the current
        # rotation, hence target.R * current.R.T is the matching world error.
        rotation = pin.log3(target.rotation @ current.rotation.T)
        return (
            np.concatenate([translation, rotation]),
            float(np.linalg.norm(translation)),
            float(np.linalg.norm(rotation)),
        )

    def _right_joints(self, q: np.ndarray) -> np.ndarray:
        return np.asarray(q[self.right_q_indices], dtype=np.float64)

    def _limit_margin(self, joints: np.ndarray) -> float:
        return float(
            np.min(
                np.minimum(
                    joints - RIGHT_ARM_IK_LOWER,
                    RIGHT_ARM_IK_UPPER - joints,
                )
            )
        )

    def _validate_limits(self, joints: np.ndarray, context: str) -> None:
        below = joints < RIGHT_ARM_IK_LOWER
        above = joints > RIGHT_ARM_IK_UPPER
        if np.any(below | above):
            bad = [
                {
                    "name": RIGHT_ARM_JOINT_NAMES[index],
                    "value": float(joints[index]),
                    "lower": float(RIGHT_ARM_IK_LOWER[index]),
                    "upper": float(RIGHT_ARM_IK_UPPER[index]),
                }
                for index in np.flatnonzero(below | above)
            ]
            raise RuntimeError(f"{context} violates G2 IK limits: {bad}")

    def solve_pose_sequence(
        self,
        joint_positions: Mapping[str, float],
        live_pose_base_link: Sequence[float],
        target_poses_base_link: Sequence[Sequence[float]],
    ) -> IKTrajectory:
        if not target_poses_base_link:
            raise ValueError("at least one target pose is required")
        q = self.configuration_from_named_state(joint_positions)
        initial_joints = self._right_joints(q)
        self._validate_limits(initial_joints, "measured configuration")

        live_pose = pose7_to_se3(live_pose_base_link)
        fk_pose = self._forward(q)
        _, initial_position_error, initial_rotation_error = self._error_world(
            fk_pose, live_pose
        )
        if (
            initial_position_error > self.initial_fk_position_tolerance_m
            or initial_rotation_error > self.initial_fk_rotation_tolerance_rad
        ):
            raise RuntimeError(
                "GDK TF and URDF FK disagree before IK: "
                f"{initial_position_error:.6f}m/"
                f"{initial_rotation_error:.6f}rad"
            )

        points: list[tuple[float, ...]] = []
        diagnostics: list[IKSolveDiagnostics] = []
        previous_joints = initial_joints.copy()
        for waypoint_index, pose7 in enumerate(target_poses_base_link):
            target = pose7_to_se3(pose7)
            iterations = 0
            position_error = math.inf
            rotation_error = math.inf
            for iteration in range(self.maximum_iterations + 1):
                current = self._forward(q)
                error, position_error, rotation_error = self._error_world(
                    current, target
                )
                iterations = iteration
                if (
                    position_error <= self.position_tolerance_m
                    and rotation_error <= self.rotation_tolerance_rad
                ):
                    break
                if iteration == self.maximum_iterations:
                    raise RuntimeError(
                        f"IK did not converge at waypoint {waypoint_index}: "
                        f"{position_error:.6f}m/{rotation_error:.6f}rad"
                    )
                jacobian = pin.computeFrameJacobian(
                    self.model,
                    self.data,
                    q,
                    self.frame_id,
                    pin.ReferenceFrame.LOCAL_WORLD_ALIGNED,
                )[:, self.right_v_indices]
                system = jacobian @ jacobian.T
                system.flat[:: system.shape[0] + 1] += self.damping
                delta = jacobian.T @ np.linalg.solve(system, error)
                norm = float(np.linalg.norm(delta))
                if norm > self.maximum_iteration_step_rad:
                    delta *= self.maximum_iteration_step_rad / norm
                q[self.right_q_indices] += delta
                # The external solver treats active G2 IK limits as hard.  It
                # never relies on endpoint compensation beyond those limits.
                q[self.right_q_indices] = np.clip(
                    q[self.right_q_indices],
                    RIGHT_ARM_IK_LOWER,
                    RIGHT_ARM_IK_UPPER,
                )

            joints = self._right_joints(q)
            self._validate_limits(joints, f"waypoint {waypoint_index}")
            step = joints - previous_joints
            maximum_step = float(np.max(np.abs(step)))
            if maximum_step > self.maximum_waypoint_joint_step_rad:
                raise RuntimeError(
                    f"waypoint {waypoint_index} joint step {maximum_step:.6f}rad "
                    f"exceeds {self.maximum_waypoint_joint_step_rad:.6f}rad"
                )
            points.append(tuple(map(float, joints)))
            diagnostics.append(
                IKSolveDiagnostics(
                    waypoint_index=waypoint_index,
                    iterations=iterations,
                    position_error_m=position_error,
                    rotation_error_rad=rotation_error,
                    joint_step_norm_rad=float(np.linalg.norm(step)),
                    joint_step_max_abs_rad=maximum_step,
                    minimum_limit_margin_rad=self._limit_margin(joints),
                )
            )
            previous_joints = joints.copy()

        return IKTrajectory(
            joint_names=RIGHT_ARM_JOINT_NAMES,
            points=tuple(points),
            diagnostics=tuple(diagnostics),
            initial_fk_position_error_m=initial_position_error,
            initial_fk_rotation_error_rad=initial_rotation_error,
        )


def as_gdk_abs_joint_actions(trajectory: IKTrajectory) -> list[dict]:
    """Convert the checked result to GDK's trajectory binding input schema."""
    return [
        {
            "right_arm": {
                "control_type": "ABS_JOINT",
                "action_data": list(point),
            }
        }
        for point in trajectory.points
    ]
