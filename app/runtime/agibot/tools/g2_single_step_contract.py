"""Finite first-action contract; no robot APIs or motion side effects."""

import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


try:
    from g2_groot_window_core import ROBOT_ID, checked_chunk
except ModuleNotFoundError:
    from agibot.tools.g2_groot_window_core import ROBOT_ID, checked_chunk


def checked_limits(value):
    if set(value) != {"max_translation_m", "max_prediction_age_ms"}:
        raise ValueError("invalid single-step limit fields")
    for key, maximum in (("max_translation_m", 0.005), ("max_prediction_age_ms", 650)):
        limit = value[key]
        if type(limit) not in (int, float) or not math.isfinite(limit) or not 0 < limit <= maximum:
            raise ValueError("single-step trial limit out of bounds: " + key)
    return dict(value)


_limits_path = Path(__file__).with_name("single_step_limits.json")
LIMITS = checked_limits(
    json.loads(_limits_path.read_text())
    if _limits_path.exists()
    else dict(max_translation_m=0.0032, max_prediction_age_ms=500)
)


def validate_request(request, clock_domain):
    if request.get("robot_id") != ROBOT_ID or request.get("clock_domain") != clock_domain:
        raise ValueError("robot/clock mismatch")
    if type(request.get("cursor")) is not int or request["cursor"] != 0:
        raise ValueError("only the first model action is authorized")
    if type(request.get("observation_ns")) is not int or request["observation_ns"] <= 0:
        raise ValueError("invalid sensor timestamp")
    checked_chunk(request["targets"])


def first_action_path(anchor, request, limits=None):
    limits = LIMITS if limits is None else checked_limits(limits)
    targets = checked_chunk(request["targets"])
    start = np.asarray(anchor["pose"], float)
    observed = np.asarray(request["source_pose"], float)
    for pose in (start, observed):
        if (
            pose.shape != (7,)
            or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:]) - 1) > 1e-6
        ):
            raise ValueError("invalid source/anchor pose")
    rotation = Rotation.from_quat(start[3:])
    mismatch = (Rotation.from_quat(observed[3:]) * rotation.inv()).magnitude()
    if np.linalg.norm(observed[:3] - start[:3]) > 0.0001 or mismatch > np.deg2rad(0.02):
        raise ValueError("source observation no longer matches robot")
    first = targets[0]
    angle = (Rotation.from_quat(first[3:7]) * rotation.inv()).magnitude()
    distance = np.linalg.norm(first[:3] - start[:3])
    if distance > limits["max_translation_m"] or angle > np.deg2rad(0.3):
        raise ValueError(
            f"first model target outside envelope: {distance * 1000:.6f} mm / {np.rad2deg(angle):.6f} deg"
        )
    held = float(anchor["end_state"]["right_end_state"]["end_states"][0]["position"])
    if not np.isfinite(held) or abs(held) > 0.03 or abs(first[7] - held) > 0.03:
        raise ValueError("gripper task gate: no gripper commands are authorized")
    u = np.arange(1, 9) / 8
    fraction = 10 * u**3 - 15 * u**4 + 6 * u**5
    path = np.empty((8, 8))
    path[:, :3] = start[:3] + fraction[:, None] * (first[:3] - start[:3])
    path[:, 3:7] = Slerp([0, 1], Rotation.from_quat([start[3:], first[3:7]]))(fraction).as_quat()
    path[:, 7] = held
    return dict(
        trajectory=path.tolist(),
        duration_s=0.5,
        model_action_index=0,
        model_target=first.tolist(),
        translation_m=float(distance),
        rotation_deg=float(np.rad2deg(angle)),
        gripper_commands=0,
        limits=dict(limits),
    )


def require_age(now_ns, observation_ns, accepted_ns, now_monotonic_ns, limits=None):
    limits = LIMITS if limits is None else checked_limits(limits)
    age_ms = (now_ns - observation_ns) / 1e6
    work_ms = (now_monotonic_ns - accepted_ns) / 1e6
    if not 0 <= age_ms <= limits["max_prediction_age_ms"]:
        raise ValueError(f"prediction expired: {age_ms:.3f} ms")
    if not 0 <= work_ms <= 250:
        raise ValueError(f"request-to-submission budget exceeded: {work_ms:.3f} ms")
    return dict(prediction_age_ms=age_ms, request_age_ms=work_ms)


def validate_initial_reference(reference):
    if (reference.get("robot_id") != ROBOT_ID
            or reference.get("verified_on_destination") is not True
            or reference.get("frame_id") != "base_link"
            or reference.get("joint_unit") != "rad"):
        raise ValueError("invalid AGI1 initial reference identity/units")
    expected = {f"idx0{i}_body_joint{i}" for i in range(1, 6)}
    expected |= {f"idx1{i}_head_joint{i}" for i in range(1, 4)}
    expected |= {f"idx{prefix}{i}_arm_{side}_joint{i}" for prefix, side in [(2, "l"), (6, "r")] for i in range(1, 8)}
    joints = reference.get("target_joints", {})
    if set(joints) != expected or not all(type(v) in (int, float) and math.isfinite(v) for v in joints.values()):
        raise ValueError("initial reference requires 22 finite named joints")
    pose = np.asarray(reference.get("target_right_pose_xyzw"), float)
    if pose.shape != (7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:]) - 1) > 1e-6:
        raise ValueError("invalid initial right pose")
    return reference


def require_initial_reference(anchor, reference):
    validate_initial_reference(reference)
    if anchor.get("aid") != ROBOT_ID:
        raise ValueError("wrong live robot identity")
    actual = {j["name"]: j["position"] for j in anchor["joints"]["states"]}
    target = reference["target_joints"]
    if set(actual) != set(target) or any(not math.isfinite(actual[n]) or abs(actual[n] - target[n]) > .005 for n in target):
        raise ValueError("robot differs from saved AGI1 initial joints")
    pose = np.asarray(anchor["pose"], float)
    wanted = np.asarray(reference["target_right_pose_xyzw"], float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError("invalid live initial pose")
    angle = (Rotation.from_quat(wanted[3:]).inv() * Rotation.from_quat(pose[3:])).magnitude()
    if np.linalg.norm(pose[:3] - wanted[:3]) > .002 or angle > np.deg2rad(.5):
        raise ValueError("robot differs from saved AGI1 initial pose")
