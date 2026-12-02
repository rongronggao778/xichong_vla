"""GR00T absolute-action windows and causal queue, without any robot API."""

import hashlib
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


ROBOT_ID = "G2A0104C300331"
RIGHT_JOINTS = tuple(f"idx6{i}_arm_r_joint{i}" for i in range(1, 8))


def checked_chunk(targets):
    targets = np.array(targets, dtype=float, copy=True)
    if targets.shape != (16, 8) or not np.isfinite(targets).all():
        raise ValueError("GR00T requires 16 finite absolute XYZ/XYZW/gripper targets")
    if not np.allclose(np.linalg.norm(targets[:, 3:7], axis=1), 1, rtol=0, atol=1e-6):
        raise ValueError("non-unit target quaternion")
    return targets


class CausalChunkQueue:
    """Never advance on receipt, planning success, or GDK submission ACK alone."""

    def __init__(self, chunk_id, targets):
        self.chunk_id = chunk_id
        self.targets = checked_chunk(targets)
        self.targets.flags.writeable = False
        self.digest = hashlib.sha256(self.targets.tobytes()).hexdigest()
        self.cursor = 0
        self.pending = None
        self.latched = False

    def reserve(self, count):
        if self.latched or self.pending is not None:
            raise ValueError("queue latched or a window is already pending")
        if type(count) is not int or not 1 <= count <= 5 or self.cursor + count > 16:
            raise ValueError("invalid causal window")
        self.pending = (self.cursor, self.cursor + count)
        return self.targets[slice(*self.pending)].copy()

    def complete(self, *, start, end, endpoint_verified, actual_pose):
        if (
            type(start) is not int
            or type(end) is not int
            or self.latched
            or self.pending != (start, end)
        ):
            raise ValueError("completion does not match the reserved window")
        pose = np.asarray(actual_pose, float)
        if (
            pose.shape != (7,)
            or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:]) - 1) > 1e-6
        ):
            self.fail()
            raise ValueError("invalid endpoint feedback")
        target = self.targets[end - 1]
        angle = (Rotation.from_quat(pose[3:]) * Rotation.from_quat(target[3:7]).inv()).magnitude()
        if (
            endpoint_verified is not True
            or np.linalg.norm(pose[:3] - target[:3]) > 0.001
            or angle > np.deg2rad(0.2)
        ):
            self.fail()
            raise ValueError("verified endpoint completion is required")
        self.cursor = end
        self.pending = None

    def fail(self):
        self.latched = True
        self.pending = None


def resample_prefix(anchor, targets, cursor=0):
    """Largest contiguous prefix in the existing local validation envelope.

    Eight equal-time points per original 100 ms target, as in PI0.5 v33.
    The first blocked target remains the next target; no scan/jump or clipping.
    """
    targets = checked_chunk(targets)
    if type(cursor) is not int or not 0 <= cursor < 16:
        raise ValueError("invalid cursor")
    start = np.asarray(anchor["pose"], float)
    if anchor["aid"] != ROBOT_ID or start.shape != (7,) or not np.isfinite(start).all():
        raise ValueError("invalid robot/anchor")
    if abs(np.linalg.norm(start[3:]) - 1) > 1e-6:
        raise ValueError("invalid anchor orientation")
    held = float(anchor["end_state"]["right_end_state"]["end_states"][0]["position"])
    if not math.isfinite(held) or abs(held) > 0.03:
        raise ValueError("arm-only validation requires closed gripper")
    accepted, boundary = [], None
    for index in range(cursor, min(cursor + 5, 16)):
        point = targets[index]
        reason = None
        angle = (Rotation.from_quat(point[3:7]) * Rotation.from_quat(start[3:]).inv()).magnitude()
        if np.linalg.norm(point[:3] - start[:3]) > 0.0032:
            reason = "translation_envelope_3.2mm"
        elif angle > np.deg2rad(0.3):
            reason = "rotation_envelope_0.3deg"
        elif abs(point[7] - held) > 0.03:
            reason = "gripper_task_gate_required"
        if reason:
            boundary = dict(index=index, reason=reason)
            break
        accepted.append(point)
    path, previous = [], start
    for point in accepted:
        fractions = np.arange(1, 9) / 8
        quats = Slerp([0, 1], Rotation.from_quat([previous[3:7], point[3:7]]))(fractions).as_quat()
        for u, quaternion in zip(fractions, quats):
            path.append([*(previous[:3] + u * (point[:3] - previous[:3])), *quaternion, held])
        previous = point[:7]
    return dict(
        cursor=cursor,
        end_cursor=cursor + len(accepted),
        action_count=len(accepted),
        trajectory=path,
        duration_s=len(accepted) * 0.1,
        boundary=boundary,
        raw_gripper_predictions=[float(p[7]) for p in accepted],
        gripper_commands=0,
        execution_enabled=False,
        motor_commands_sent=0,
    )


def window_rate_plan(points, q0, config, action_count):
    points, q0 = np.asarray(points, float), np.asarray(q0, float)
    if type(action_count) is not int or not 1 <= action_count <= 5:
        raise ValueError("invalid action count")
    if (
        points.shape != (8 * action_count, 7)
        or q0.shape != (7,)
        or not np.isfinite(points).all()
        or not np.isfinite(q0).all()
    ):
        raise ValueError("invalid whole-window joint path")
    joints = {j["name"]: j for group in config["joints"] for j in group}
    limits = np.array([joints[n].get("position_ik", joints[n]["position"]) for n in RIGHT_JOINTS])
    vl = np.array([joints[n]["velocity"] for n in RIGHT_JOINTS])
    al = np.array([joints[n]["acceleration"] for n in RIGHT_JOINTS])
    if (
        not np.isfinite(limits).all()
        or np.any(limits[:, 0] >= limits[:, 1])
        or not np.isfinite([vl, al]).all()
        or np.any(vl <= 0)
        or np.any(al <= 0)
    ):
        raise ValueError("invalid configured limits")
    if np.any(points < limits[:, 0]) or np.any(points > limits[:, 1]):
        raise ValueError("active joint limit exceeded")
    duration = action_count * 0.1

    def fractions(duration):
        dt = duration / len(points)
        v = np.diff(np.vstack([q0, points, points[-1]]), axis=0) / dt
        a = np.diff(np.vstack([np.zeros(7), v, np.zeros(7)]), axis=0) / dt
        return float(np.max(np.abs(v) / vl)), float(np.max(np.abs(a) / al))

    v, a = fractions(duration)
    scale = max(1, v / 0.05, math.sqrt(a / 0.05))
    if scale > 1:
        duration = math.ceil(duration * scale * 1.05 / 0.005) * 0.005
    v, a = fractions(duration)
    return dict(
        duration_s=duration,
        native_duration_s=action_count * 0.1,
        rate_pass=max(v, a) <= 0.05,
        duration_pass=duration <= 0.5,
        velocity_fraction=v,
        acceleration_fraction=a,
        retimed=duration != action_count * 0.1,
        robot_actions=[
            {"right_arm": {"control_type": "ABS_JOINT", "action_data": p.tolist()}} for p in points
        ],
        execution_enabled=False,
        motor_commands_sent=0,
    )
