"""Pure ABS_JOINT packet adapter. Contains no GDK client or publisher."""

import math

import numpy as np


RIGHT_JOINTS = tuple(f"idx6{i}_arm_r_joint{i}" for i in range(1, 8))


def bounded_pose_targets(start, end):
    """Forty smooth pose samples for <=3.2 mm / <=0.3 degree envelope tests."""
    from scipy.spatial.transform import Rotation

    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    if start.shape != (8,) or end.shape != (8,) or not np.isfinite([start, end]).all():
        raise ValueError("invalid pose")
    if abs(start[7] - end[7]) > 1e-9:
        raise ValueError("gripper change forbidden")
    if any(abs(np.linalg.norm(p[3:7]) - 1) > 1e-6 for p in (start, end)):
        raise ValueError("invalid quaternion")
    initial = Rotation.from_quat(start[3:7])
    delta = (Rotation.from_quat(end[3:7]) * initial.inv()).as_rotvec()
    if np.linalg.norm(end[:3] - start[:3]) > 0.0032 or np.linalg.norm(delta) > np.deg2rad(0.3):
        raise ValueError("envelope exceeded")
    u = np.arange(1, 41) / 40
    f = 10 * u**3 - 15 * u**4 + 6 * u**5
    result = np.tile(start, (40, 1))
    result[:, :3] += f[:, None] * (end[:3] - start[:3])
    result[:, 3:7] = (Rotation.from_rotvec(f[:, None] * delta) * initial).as_quat()
    return result


def quintic_targets(start, end, *, duration_s=0.5, samples=40):
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    if start.shape != (8,) or end.shape != (8,) or not np.isfinite([start, end]).all():
        raise ValueError("expected finite XYZ XYZW gripper targets")
    if not np.allclose(start[3:], end[3:], atol=1e-12, rtol=0):
        raise ValueError("first test supports translation only, fixed orientation/gripper")
    if not math.isfinite(duration_s) or not 0.5 <= duration_s <= 1.0 or samples != 40:
        raise ValueError("first test requires 40 points and duration 0.5..1.0 s")
    if abs(np.linalg.norm(start[3:7]) - 1.0) > 1e-6:
        raise ValueError("non-unit quaternion")
    if not 0 < np.linalg.norm(end[:3] - start[:3]) <= 0.003000001:
        raise ValueError("translation must be in (0, 3 mm]")
    # Vendor example places point i at (i+1)/N of the whole duration.
    u = np.arange(1, samples + 1, dtype=float) / samples
    fraction = 10 * u**3 - 15 * u**4 + 6 * u**5
    return start[None, :] + fraction[:, None] * (end - start)[None, :]


def checked_actions(points, joint_names):
    if tuple(joint_names) != RIGHT_JOINTS:
        raise ValueError("incorrect joint order")
    points = np.asarray(points, dtype=float)
    if points.shape != (40, 7) or not np.isfinite(points).all():
        raise ValueError("expected 40 finite seven-joint points")
    return [{"right_arm": {"control_type": "ABS_JOINT", "action_data": p.tolist()}} for p in points]


def build_protobuf(points, joint_names, *, duration_s, timestamp_ns):
    """Build only; timestamp=0 permits an explicitly non-live audit artifact."""
    actions = checked_actions(points, joint_names)
    if not math.isfinite(duration_s) or not 0.5 <= duration_s <= 1.0:
        raise ValueError("invalid duration")
    if not isinstance(timestamp_ns, int) or timestamp_ns < 0:
        raise ValueError("invalid timestamp")
    from genie_msgs_pb.msg.TrajectoryTrackingControl_pb2 import TrajectoryTrackingControl

    message = TrajectoryTrackingControl()
    message.header.stamp.sec = timestamp_ns // 1_000_000_000
    message.header.stamp.nanosec = timestamp_ns % 1_000_000_000
    message.trajectory_reference_time = duration_s
    for action in actions:
        group = message.retarget_groups_trajectory.add().retarget_infos.add()
        group.group_id = 3
        group.control_type = 3
        group.target_joint_positions.extend(action["right_arm"]["action_data"])
    return message
