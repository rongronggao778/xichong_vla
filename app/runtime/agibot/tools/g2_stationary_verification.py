"""Read-only stationary image/state comparison, usable on workstation or robot."""

import numpy as np


try:
    from g2_continuous_contract import (
        HOLD_TRANSLATION_M,
        delta,
        scene_scores,
        validate_scene_scores,
    )
except ModuleNotFoundError:
    from agibot.tools.g2_continuous_contract import (
        HOLD_TRANSLATION_M,
        delta,
        scene_scores,
        validate_scene_scores,
    )


def sensor_stamp(meta):
    return min(
        *(i["timestamp_ns"] for i in meta["images"]),
        meta["right_eef_tf_timestamp_ns"],
        int(meta["right_joint_health"]["timestamp"]),
    )


def stationary_verification(
    before,
    after,
    evidence=None,
    gripper_reference=0.0,
    regions=None,
    scene_change_policy="block",
    head_fraction_limit=0.01,
    native_collision_required=True,
):

    a, b = before.metadata, after.metadata
    if sensor_stamp(b) <= sensor_stamp(a):
        raise ValueError("stationary verification camera/state did not advance")
    d, angle = delta(a["right_eef_xyz_quaternion_xyzw"], b["right_eef_xyz_quaternion_xyzw"])
    joints = {j["name"]: j["position"] for j in a["right_joint_health"]["joints"]}
    if (
        d > HOLD_TRANSLATION_M
        or angle > 0.02
        or any(
            abs(j["position"] - joints[j["name"]]) > 0.0002
            for j in b["right_joint_health"]["joints"]
        )
    ):
        raise ValueError("robot moved during stationary inference")
    health = b["motion_control_health"]
    if (
        (health["mode"], health["control_mode"], health["error_code"]) != (1, 1, 0)
        or b["collision_protection"]["is_enabled"] is not native_collision_required
        or b["right_gripper"]["error_code"] != 0
        or not np.isfinite(gripper_reference)
        or abs(b["right_gripper"]["raw_position"] - gripper_reference) > 0.03
        or abs(b["right_gripper"]["raw_position"] - a["right_gripper"]["raw_position"]) > 0.01
        or any(j["error_code"] for j in b["right_joint_health"]["joints"])
    ):
        raise ValueError("stationary verification health/hold failed")
    images = {}
    for name in ("head_color_rgb", "hand_right_rgb"):
        old, new = getattr(before, name), getattr(after, name)
        images[name] = scene_scores(old, new, regions[name] if regions is not None else None)
    if evidence is not None:
        evidence["images"] = images
    warnings = validate_scene_scores(images, regions, scene_change_policy, head_fraction_limit)
    if evidence is not None:
        evidence["scene_warnings"] = warnings
    return dict(observation_ns=sensor_stamp(b), images=images, scene_warnings=warnings,
                scene_change_policy=scene_change_policy)
