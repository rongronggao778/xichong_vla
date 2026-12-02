"""GDK A2D packets: right arm and right effector on one trajectory clock."""

import numpy as np


def coupled_actions(joints, grippers):
    q, g = np.asarray(joints, float), np.asarray(grippers, float)
    if q.ndim != 2 or q.shape[1] != 7 or g.shape != (len(q),) or not len(q):
        raise ValueError("paired arm/gripper sample counts differ")
    if not np.isfinite(q).all() or not np.isfinite(g).all():
        raise ValueError("nonfinite coupled targets")
    if np.any(g < -0.785 - 1e-6) or np.any(g > 0.02):
        raise ValueError("coupled gripper outside native-radian range")
    return [
        dict(
            right_arm=dict(control_type="ABS_JOINT", action_data=p.tolist()),
            right_effector=dict(control_type="ABS_JOINT", action_data=[float(v)]),
        )
        for p, v in zip(q, g)
    ]
