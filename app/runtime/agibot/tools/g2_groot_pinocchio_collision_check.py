#!/usr/bin/env python3
"""Pure-compute collision preflight for a retimed G2 right-arm trajectory.

This tool is intended to run on the G2 computer, where the exact identified
URDF and Pinocchio/HPP-FCL runtime are installed.  It reads live joint state to
anchor the robot model, solves right-arm IK for each Cartesian trajectory
sample, and checks joint limits and SRDF-filtered self-collision pairs.

It imports no command publisher and calls no robot motion API.  Environment
collision remains false unless a separately calibrated scene checker is added.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np


SCHEMA = "g2_groot_right_action_safety_v1"
CHECKER_ID = "g2_pinocchio_3_7_hppfcl_3_0_self_collision_v1"
RIGHT_ARM_JOINTS = tuple(f"idx6{index}_arm_r_joint{index}" for index in range(1, 8))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path("/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf"),
    )
    parser.add_argument(
        "--srdf",
        type=Path,
        default=Path(
            "/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/"
            "G2_t2_crsB_omnipicker.srdf"
        ),
    )
    parser.add_argument("--package-root", default="/home/agi/app/share")
    parser.add_argument("--position-tolerance-m", type=float, default=0.00025)
    parser.add_argument("--rotation-tolerance-deg", type=float, default=0.05)
    parser.add_argument("--max-iterations", type=int, default=80)
    return parser.parse_args()


def trajectory_sha256(trajectory: np.ndarray) -> str:
    array = np.ascontiguousarray(np.asarray(trajectory, dtype="<f8"))
    if array.ndim != 2 or array.shape[1] != 8 or not len(array):
        raise ValueError("trajectory must have shape (T,8) with T>0")
    digest = hashlib.sha256()
    digest.update(SCHEMA.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quaternion_rotation(pin: Any, xyzw: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(xyzw, dtype=np.float64)
    quaternion /= np.linalg.norm(quaternion)
    return pin.Quaternion(float(quaternion[3]), *map(float, quaternion[:3])).matrix()


def apply_mimic_feedback(urdf: Path, feedback: dict[str, float]) -> None:
    for joint in ET.parse(urdf).getroot().findall("joint"):
        mimic = joint.find("mimic")
        if mimic is None or mimic.attrib["joint"] not in feedback:
            continue
        feedback[joint.attrib["name"]] = (
            feedback[mimic.attrib["joint"]] * float(mimic.attrib.get("multiplier", "1"))
            + float(mimic.attrib.get("offset", "0"))
        )


def set_named_positions(model: Any, q: np.ndarray, positions: dict[str, float]) -> None:
    for joint_id, name in enumerate(model.names):
        if joint_id == 0 or name not in positions:
            continue
        joint = model.joints[joint_id]
        if joint.nq != 1:
            raise ValueError(f"cannot assign non-scalar joint {name}: nq={joint.nq}")
        q[joint.idx_q] = positions[name]


def pose_errors(pin: Any, actual: Any, desired: Any) -> tuple[np.ndarray, float, float]:
    error = pin.log6(actual.actInv(desired)).vector
    return error, float(np.linalg.norm(error[:3])), math.degrees(float(np.linalg.norm(error[3:])))


def solve_right_arm_ik(
    pin: Any,
    model: Any,
    data: Any,
    q_start: np.ndarray,
    frame_id: int,
    target: np.ndarray,
    active_velocity_indices: np.ndarray,
    active_position_indices: np.ndarray,
    position_tolerance_m: float,
    rotation_tolerance_deg: float,
    max_iterations: int,
) -> tuple[np.ndarray, int, float, float]:
    desired = pin.SE3(quaternion_rotation(pin, target[3:7]), target[:3])
    q = q_start.copy()
    rotation_tolerance_rad = math.radians(rotation_tolerance_deg)
    position_error = math.inf
    rotation_error = math.inf
    for iteration in range(max_iterations + 1):
        pin.forwardKinematics(model, data, q)
        actual = pin.updateFramePlacement(model, data, frame_id)
        error, position_error, rotation_error_deg = pose_errors(pin, actual, desired)
        rotation_error = math.radians(rotation_error_deg)
        if position_error <= position_tolerance_m and rotation_error <= rotation_tolerance_rad:
            return q, iteration, position_error, rotation_error_deg
        if iteration == max_iterations:
            break
        jacobian = pin.computeFrameJacobian(model, data, q, frame_id, pin.ReferenceFrame.LOCAL)
        reduced = jacobian[:, active_velocity_indices]
        damping = 1e-6
        velocity = reduced.T @ np.linalg.solve(
            reduced @ reduced.T + damping * np.eye(6), error
        )
        max_component = float(np.max(np.abs(velocity)))
        if max_component > 0.4:
            velocity *= 0.4 / max_component
        q[active_position_indices] += 0.7 * velocity
        q[active_position_indices] = np.clip(
            q[active_position_indices],
            model.lowerPositionLimit[active_position_indices],
            model.upperPositionLimit[active_position_indices],
        )
    raise RuntimeError(
        f"IK did not converge: position_error_m={position_error:.6g}, "
        f"rotation_error_deg={math.degrees(rotation_error):.6g}"
    )


def main() -> None:
    args = parse_args()
    payload = json.loads(args.trajectory.read_text())
    trajectory = np.asarray(payload.get("trajectory", payload), dtype=np.float64)
    digest = trajectory_sha256(trajectory)
    expected_digest = payload.get("trajectory_sha256") if isinstance(payload, dict) else None
    if expected_digest is not None and expected_digest != digest:
        raise ValueError(f"trajectory digest mismatch: expected={expected_digest}, actual={digest}")

    import agibot_gdk
    import pinocchio as pin

    if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
        raise RuntimeError("agibot_gdk.gdk_init failed")
    try:
        robot = agibot_gdk.Robot()
        time.sleep(0.5)
        joint_message = robot.get_joint_states()
        end_state = robot.get_end_state()
    finally:
        agibot_gdk.gdk_release()

    feedback = {
        str(item["name"]): float(item["position"]) for item in joint_message.get("states", [])
    }
    feedback["idx31_gripper_l_inner_joint1"] = float(
        end_state["left_end_state"]["end_states"][0]["position"]
    )
    feedback["idx71_gripper_r_inner_joint1"] = float(
        end_state["right_end_state"]["end_states"][0]["position"]
    )
    apply_mimic_feedback(args.urdf, feedback)

    model, collision_model, _ = pin.buildModelsFromUrdf(
        str(args.urdf), str(args.package_root)
    )
    collision_model.addAllCollisionPairs()
    pin.removeCollisionPairs(model, collision_model, str(args.srdf), False)
    q = pin.neutral(model)
    set_named_positions(model, q, feedback)
    model_data = model.createData()
    collision_data = collision_model.createData()
    frame_id = model.getFrameId("arm_r_end_link")
    active_joint_ids = [model.getJointId(name) for name in RIGHT_ARM_JOINTS]
    active_position_indices = np.asarray(
        [model.joints[joint_id].idx_q for joint_id in active_joint_ids], dtype=np.int64
    )
    active_velocity_indices = np.asarray(
        [model.joints[joint_id].idx_v for joint_id in active_joint_ids], dtype=np.int64
    )

    failures: list[dict[str, Any]] = []
    collisions: list[dict[str, Any]] = []
    maximum_position_error_m = 0.0
    maximum_rotation_error_deg = 0.0
    maximum_iterations = 0
    for index, target in enumerate(trajectory):
        try:
            q, iterations, position_error_m, rotation_error_deg = solve_right_arm_ik(
                pin,
                model,
                model_data,
                q,
                frame_id,
                target,
                active_velocity_indices,
                active_position_indices,
                args.position_tolerance_m,
                args.rotation_tolerance_deg,
                args.max_iterations,
            )
        except RuntimeError as error:
            failures.append({"step": index, "reason": str(error)})
            break
        maximum_iterations = max(maximum_iterations, iterations)
        maximum_position_error_m = max(maximum_position_error_m, position_error_m)
        maximum_rotation_error_deg = max(maximum_rotation_error_deg, rotation_error_deg)

        master_gripper = float(target[7])
        gripper_positions = {"idx71_gripper_r_inner_joint1": master_gripper}
        apply_mimic_feedback(args.urdf, gripper_positions)
        set_named_positions(model, q, gripper_positions)
        out_of_limit = np.flatnonzero(
            (q < model.lowerPositionLimit - 1e-9) | (q > model.upperPositionLimit + 1e-9)
        )
        if len(out_of_limit):
            failures.append(
                {"step": index, "reason": "joint_limit", "indices": out_of_limit.tolist()}
            )
            break
        pin.computeCollisions(model, model_data, collision_model, collision_data, q, False)
        step_pairs = []
        for pair_index, result in enumerate(collision_data.collisionResults):
            if not result.isCollision():
                continue
            pair = collision_model.collisionPairs[pair_index]
            step_pairs.append(
                [
                    collision_model.geometryObjects[pair.first].name,
                    collision_model.geometryObjects[pair.second].name,
                ]
            )
        if step_pairs:
            collisions.append({"step": index, "pairs": step_pairs})
            break

    joint_limits_ok = not any(item.get("reason") == "joint_limit" for item in failures)
    ik_ok = not failures
    self_collision_free = not collisions and ik_ok
    certificate = {
        "trajectory_sha256": digest,
        "joint_limits_ok": joint_limits_ok and ik_ok,
        "joint_dynamics_ok": bool(payload.get("joint_dynamics_ok", False)),
        "self_collision_free": self_collision_free,
        "environment_collision_free": False,
        "checker_id": CHECKER_ID,
        "robot_model_sha256": file_sha256(args.urdf),
        "scene_id": "UNAVAILABLE_XICHONG_CALIBRATED_SCENE",
    }
    report = {
        "status": "PASS_SELF_COLLISION_ONLY" if self_collision_free else "FAIL",
        "control_api_exposed": False,
        "motor_commands_sent": 0,
        "trajectory_points": len(trajectory),
        "collision_geometry_count": len(collision_model.geometryObjects),
        "collision_pair_count": len(collision_model.collisionPairs),
        "maximum_ik_iterations": maximum_iterations,
        "maximum_position_error_m": maximum_position_error_m,
        "maximum_rotation_error_deg": maximum_rotation_error_deg,
        "ik_failures": failures,
        "collisions": collisions,
        "certificate": certificate,
        "note": "No calibrated Xichong scene model was available; environment proof stays false.",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
