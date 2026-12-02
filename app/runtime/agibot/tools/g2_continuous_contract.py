"""Bounded receding-horizon placement-and-hold contract; no hardware imports."""

from collections import deque
import math
import re

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


try:
    from g2_groot_window_core import RIGHT_JOINTS, ROBOT_ID, checked_chunk
except ModuleNotFoundError:
    from agibot.tools.g2_groot_window_core import RIGHT_JOINTS, ROBOT_ID, checked_chunk


# Continuous pre-send tolerance; execution tracking limits are separate.
HOLD_TRANSLATION_M = 0.0002


def autonomous_model_workflow(cfg):
    return bool(
        cfg.get("coupled_workflow")
        and cfg.get("release_position_gate") == "model_output"
        and not cfg.get("operator_placement_confirmation", False)
    )


def joint_step_prediction_rejection(error):
    return re.search(
        r"(?:^|RuntimeError: )waypoint \d+ joint step [0-9.]+rad exceeds [0-9.]+rad$",
        str(error),
    ) is not None


def recoverable_prediction_rejection(error):
    """Only local planning/freshness failures before any action submission."""
    message = str(error)
    while message.startswith(("ValueError: ", "RuntimeError: ")):
        message = message.split(": ", 1)[1]
    return bool(
        message in {
            "window_translation_limit", "window_rotation_limit",
            "local planning deadline exceeded",
            "source observation differs from current anchor",
        }
        or message.startswith("prediction expired: ")
        or joint_step_prediction_rejection(error)
    )


def watchdog_failure_reason(guard, now_ns, max_gap_ms):
    """Return the watchdog fault, allowing a blocking GDK motion call to finish.

    During EXECUTING the controller owns the active trajectory and the guard's
    absolute deadline is the liveness bound.  The short heartbeat bound applies
    everywhere else, where feedback reads are expected to remain non-blocking.
    """
    deadline_ns = guard.get("deadline_ns")
    if deadline_ns is not None and now_ns > deadline_ns:
        return "local execution/session deadline expired"
    heartbeat_age_ns = now_ns - guard["heartbeat_ns"]
    if guard.get("state") != "EXECUTING" and not (0 <= heartbeat_age_ns <= int(max_gap_ms * 1e6)):
        return "monitor heartbeat expired"
    return None


def controller_reported_collision(error):
    """Distinguish a native collision from the monitor's generic status prefix."""
    message = str(error).lower().replace(" ", "")
    if "collisiondetected" in message:
        return True
    return "pairs=" in message and "pairs=[],[]" not in message


def require_live_reference(cfg):
    status = cfg.get("station_reference_status")
    if status == "verified_current_station":
        return
    if (
        status in ("verified_recorded_path", "operator_confirmed_return_path")
        and cfg.get("task_kind") == "return_training_start_hold"
    ):
        return
    raise ValueError(
        "Current AGI1 station is not calibrated; training-station coordinates cannot authorize motion."
    )


def pose7(value):
    p = np.asarray(value, float)
    if p.shape != (7,) or not np.isfinite(p).all() or abs(np.linalg.norm(p[3:]) - 1) > 1e-6:
        raise ValueError("invalid XYZ/XYZW pose")
    return p


def delta(a, b):
    a, b = pose7(a), pose7(b)
    return float(np.linalg.norm(a[:3] - b[:3])), float(
        np.rad2deg((Rotation.from_quat(a[3:]) * Rotation.from_quat(b[3:]).inv()).magnitude())
    )


def profile(value):
    value = dict(value)
    timing_mode = value.setdefault("trajectory_timing_mode", "rate_limited")
    if timing_mode not in ("rate_limited", "training_rate_with_physical_limits"):
        raise ValueError("invalid trajectory timing mode")
    training_hz = value.setdefault("training_hz", 10.0)
    if type(training_hz) not in (int, float) or not math.isfinite(training_hz) or training_hz <= 0:
        raise ValueError("invalid training rate")
    if timing_mode == "training_rate_with_physical_limits":
        if abs(float(training_hz) - 10.0) > 1e-9:
            raise ValueError("this checkpoint requires the recorded 10 Hz training rate")
        for key in (
            "right_gripper_velocity_limit_rad_s",
            "right_gripper_acceleration_limit_rad_s2",
        ):
            limit = value.get(key)
            if type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0:
                raise ValueError(f"invalid {key}")
        for key, label in (
            ("placement_release_joint_dynamics_fraction", "placement/release"),
            ("return_joint_dynamics_fraction", "return"),
        ):
            fraction = value.get(key)
            if (
                type(fraction) not in (int, float)
                or not math.isfinite(fraction)
                or not 0.2 <= fraction <= 0.8
            ):
                raise ValueError(f"invalid {label} joint dynamics fraction")
    coupled = value.setdefault("coupled_window", False)
    h16 = value.setdefault("full_h16", False)
    if type(h16) is not bool or (h16 and (not coupled or value.get("max_actions") != 16)):
        raise ValueError("full H16 requires 16 coupled actions")
    adaptive = value.setdefault("adaptive_station_horizon", False)
    if type(adaptive) is not bool or (adaptive and not h16):
        raise ValueError("adaptive station horizon requires H16 predictions")
    if adaptive:
        near = value.setdefault("station_near_radius_m", 0.08)
        close = value.setdefault("station_close_radius_m", 0.04)
        if (
            any(type(v) not in (int, float) or not math.isfinite(v) for v in (near, close))
            or not 0 < close < near <= 0.15
        ):
            raise ValueError("invalid station horizon radii")
        for key, default in (("station_near_actions", 4), ("station_close_actions", 1)):
            steps = value.setdefault(key, default)
            if type(steps) is not int or not 1 <= steps <= 4:
                raise ValueError("invalid station horizon action count")
        if value["station_close_actions"] > value["station_near_actions"]:
            raise ValueError("close horizon must not exceed near horizon")
        return_actions = value.setdefault("return_station_actions", 8)
        if type(return_actions) is not int or not 1 <= return_actions <= 16:
            raise ValueError("invalid return station action count")
        placement_actions = value.setdefault("placement_release_actions", 4)
        if type(placement_actions) is not int or not 1 <= placement_actions <= 16:
            raise ValueError("invalid placement/release action count")
    if h16 and any(
        value.get(k, False)
        for k in (
            "split_first_target",
            "reobserve_each_release_action",
            "reobserve_before_predicted_release",
        )
    ):
        raise ValueError("full H16 cannot split or truncate a model chunk")
    workflow = value.setdefault("coupled_workflow", False)
    if type(workflow) is not bool or (workflow and not coupled):
        raise ValueError("coupled workflow requires paired arm/gripper execution")
    release_gate = value.setdefault("release_position_gate", "recorded_pose")
    if release_gate not in ("recorded_pose", "model_output"):
        raise ValueError("invalid release position gate")
    if release_gate == "model_output":
        if not workflow:
            raise ValueError("model-output release requires coupled workflow")
        model_release_reference(value)
    if workflow and value.get("require_model_release_at_station") is not True:
        raise ValueError("coupled workflow requires model release and placement verification")
    if type(coupled) is not bool or (
        coupled
        and (
            value.get("task_kind") != "right_arm_place_and_hold"
            or (not workflow and value.get("max_cycles") != 1)
        )
    ):
        raise ValueError("coupled commissioning requires one placement window")
    if type(value.setdefault("reobserve_each_release_action", False)) is not bool:
        raise ValueError("invalid release reobservation policy")
    if type(value.setdefault("require_two_end_seating", False)) is not bool:
        raise ValueError("invalid two-end seating requirement")
    if type(value.setdefault("reobserve_before_predicted_release", False)) is not bool:
        raise ValueError("invalid placement reobservation policy")
    stationary_endpoint = value.setdefault("model_stationary_endpoint_m", 0.01)
    startup_endpoint = value.setdefault("startup_smoothing_endpoint_m", 0.06)
    stationary_rotation = value.setdefault("model_stationary_rotation_deg", 1.5)
    stationary_gripper = value.setdefault("model_stationary_gripper_change", 0.02)
    if (
        type(stationary_endpoint) not in (int, float)
        or not math.isfinite(stationary_endpoint)
        or not 0.001 <= stationary_endpoint <= 0.02
        or type(startup_endpoint) not in (int, float)
        or not math.isfinite(startup_endpoint)
        or not stationary_endpoint <= startup_endpoint <= 0.08
        or type(stationary_rotation) not in (int, float)
        or not math.isfinite(stationary_rotation)
        or not 0.1 <= stationary_rotation <= 2.0
        or type(stationary_gripper) not in (int, float)
        or not math.isfinite(stationary_gripper)
        or not 0.005 <= stationary_gripper <= 0.03
    ):
        raise ValueError("invalid model stationary-intent thresholds")
    first_rotation = value.setdefault(
        "max_first_target_rotation_deg", value["max_window_rotation_deg"]
    )
    if (
        type(first_rotation) not in (int, float)
        or not math.isfinite(first_rotation)
        or not 0 < first_rotation <= 6
    ):
        raise ValueError("invalid first target rotation bound")
    interpolation_substeps = value.setdefault("interpolation_substeps_per_model_action", 8)
    if type(interpolation_substeps) is not int or not 1 <= interpolation_substeps <= 8:
        raise ValueError("invalid model-action interpolation substeps")
    if type(value.setdefault("native_collision_detection_enabled", True)) is not bool:
        raise ValueError("invalid native collision detection policy")
    interpolation_control_period = value.setdefault(
        "interpolation_control_period_s", 1.0 / float(training_hz)
    )
    if (
        type(interpolation_control_period) not in (int, float)
        or not math.isfinite(interpolation_control_period)
        or not 0.05 <= interpolation_control_period <= 0.25
    ):
        raise ValueError("invalid interpolated control period")
    for key in (
        "interpolation_substeps_use_training_period",
        "tracking_deviation_diagnostic_only",
    ):
        if type(value.setdefault(key, False)) is not bool:
            raise ValueError("invalid " + key)
    per_step_translation = value.setdefault("max_interpolated_translation_m", 0.0032)
    if (
        type(per_step_translation) not in (int, float)
        or not math.isfinite(per_step_translation)
        or not 0 < per_step_translation <= 0.02
    ):
        raise ValueError("invalid interpolated translation bound")
    # This bound is per interpolated sample, not per model action. The original
    # H16 profile keeps eight samples and its validated 0.3 degree envelope;
    # isolated short-horizon profiles may use fewer, correspondingly larger steps.
    per_step_rotation = value.setdefault("max_interpolated_rotation_deg", 0.3)
    if (
        type(per_step_rotation) not in (int, float)
        or not math.isfinite(per_step_rotation)
        or not 0 < per_step_rotation <= 3.0
    ):
        raise ValueError("invalid interpolated rotation bound")
    if type(value.setdefault("subdivide_model_rotation", False)) is not bool:
        raise ValueError("invalid rotation subdivision policy")
    dynamics_fraction = value.setdefault("max_joint_dynamics_fraction", 0.05)
    if (
        type(dynamics_fraction) not in (int, float)
        or not math.isfinite(dynamics_fraction)
        or not 0.01 <= dynamics_fraction <= 0.20
    ):
        raise ValueError("invalid joint dynamics fraction")
    settle_timeout = value.setdefault("max_endpoint_settle_s", 1.5)
    if (
        type(settle_timeout) not in (int, float)
        or not math.isfinite(settle_timeout)
        or not 0.5 <= settle_timeout <= 3.0
    ):
        raise ValueError("invalid endpoint settling timeout")
    monitor_gap_ms = value.setdefault("max_monitor_gap_ms", 250)
    if (
        type(monitor_gap_ms) not in (int, float)
        or not math.isfinite(monitor_gap_ms)
        or not 100 <= monitor_gap_ms <= 500
    ):
        raise ValueError("invalid monitor gap limit")
    if value.setdefault("scene_change_policy", "block") not in ("block", "warn"):
        raise ValueError("invalid scene change policy")
    head_scene_fraction_limit(value.get("head_scene_fraction_limit", 0.01))
    regions = value.get("scene_comparison_regions")
    if regions is not None:
        if not isinstance(regions, dict) or set(regions) != {"head_color_rgb", "hand_right_rgb"}:
            raise ValueError("both scene comparison regions are required")
        for rectangles in regions.values():
            comparison_mask(rectangles)
    if "gripper_hold_reference" in value:
        reference = value["gripper_hold_reference"]
        if (
            value.get("task_kind") not in ("return_training_start_hold", "policy_return_open")
            or type(reference) not in (int, float)
            or not math.isfinite(reference)
            or not -0.805 <= reference <= 0.02
        ):
            raise ValueError("gripper reference is only allowed for an explicit return task")
    if (
        value.get("task_kind") == "policy_return_open"
        and not -0.805 <= value.get("gripper_hold_reference", 0) <= -0.70
    ):
        raise ValueError("policy return requires the verified open gripper target")
    split = value.setdefault("split_first_target", False)
    if type(split) is not bool:
        raise ValueError("invalid split_first_target")
    if split:
        bound = value.get("max_first_target_distance_m")
        if type(bound) not in (float, int) or not math.isfinite(bound) or not 0 < bound <= 0.04:
            raise ValueError("invalid first target distance bound")
    strategy = value.setdefault("execution_strategy", "strict_fresh")
    if strategy not in ("strict_fresh", "stationary_segmented"):
        raise ValueError("unknown execution strategy")
    if type(value.setdefault("robot_local_verification", False)) is not bool:
        raise ValueError("robot_local_verification must be boolean")
    unlimited = value.setdefault("unlimited_stationary_wait", False)
    if type(unlimited) is not bool or (unlimited and strategy != "stationary_segmented"):
        raise ValueError("unlimited waiting requires stationary verification")
    if strategy == "stationary_segmented":
        for key, low, high in (
            ("max_stationary_observation_age_ms", 650, 10000),
            ("stationary_settle_ms", 100, 1000),
        ):
            x = value.get(key)
            if type(x) not in (int, float) or not math.isfinite(x) or not low <= x <= high:
                raise ValueError("invalid stationary setting: " + key)
    hold_translation_tolerance = value.setdefault(
        "hold_translation_tolerance_m", HOLD_TRANSLATION_M
    )
    if (
        type(hold_translation_tolerance) not in (int, float)
        or not math.isfinite(hold_translation_tolerance)
        or not HOLD_TRANSLATION_M <= hold_translation_tolerance <= 0.001
    ):
        raise ValueError("invalid hold translation tolerance")
    if value.get("robot_id") != ROBOT_ID:
        raise ValueError("wrong continuous-profile robot")
    pose7(value["station_pose"])
    references = value.get("placement_references")
    if references is not None:
        minimum = 1 if value.get("reference_type") == "agi2_recorded_pre_release" else 3
        if not isinstance(references, list) or len(references) < minimum:
            raise ValueError("placement reference set is incomplete")
        episodes = set()
        for reference in references:
            pose7(reference["pose"])
            if "return_pose" in reference:
                pose7(reference["return_pose"])
                if not -0.805 <= reference.get("return_gripper", 0) <= -0.70:
                    raise ValueError("training return endpoint is not open")
            if reference["episode"] in episodes:
                raise ValueError("duplicate placement reference episode")
            episodes.add(reference["episode"])
    bounds = np.asarray(value["workspace_xyz_m"], float)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all() or np.any(bounds[0] >= bounds[1]):
        raise ValueError("invalid task workspace")
    if not np.all(
        (value["station_pose"][:3] >= bounds[0]) & (value["station_pose"][:3] <= bounds[1])
    ):
        raise ValueError("station outside workspace")
    h4x2 = (
        value.get("horizon_profile") == "H4_x2"
        and coupled
        and value.get("max_actions") == 4
        and interpolation_substeps == 2
    )
    h8x2 = (
        value.get("horizon_profile") == "H8_x2"
        and coupled
        and value.get("max_actions") == 8
        and interpolation_substeps == 2
    )
    for key, cap in (
        (
            "max_window_path_m",
            16 * 0.0256 if h16 else 0.16 if h4x2 or h8x2 else 0.03,
        ),
        (
            "max_window_rotation_deg",
            16 * 2.4 if h16 else 20 if h4x2 or h8x2 else 3,
        ),
        # Coupled windows contain up to 16 model steps. Retiming keeps the
        # existing rate caps; a short wall-clock cap must not force acceleration.
        ("max_duration_s", 20 if h16 else 10 if coupled else 3),
        ("max_observation_age_ms", 2000 if h8x2 else 750),
        (
            "max_planning_ms",
            3500
            if strategy == "stationary_segmented"
            else 1000
            if h8x2
            else 650
            if value.get("local_fixed_return_plan") is not None
            and value.get("task_kind") == "return_training_start_hold"
            and strategy == "strict_fresh"
            else 500,
        ),
        ("station_tolerance_m", 0.005),
        ("station_tolerance_deg", 3),
        ("max_session_s", 300),
        ("max_total_path_m", 1),
    ):
        x = value[key]
        if type(x) not in (int, float) or not math.isfinite(x) or not 0 < x <= cap:
            raise ValueError("invalid bounded continuous setting: " + key)
    for key, cap in (
        ("max_actions", 16 if coupled else 3),
        ("max_cycles", 200),
        ("max_rejections", 5),
    ):
        if type(value[key]) is not int or not 1 <= value[key] <= cap:
            raise ValueError("invalid continuous count: " + key)
    return value


def in_workspace(pose, cfg):
    p = pose7(pose)
    bounds = np.asarray(cfg["workspace_xyz_m"])
    if np.any(p[:3] < bounds[0]) or np.any(p[:3] > bounds[1]):
        raise ValueError("outside task workspace")


def fixed_return_plan(cfg):
    """Explicit deterministic reset only; inference profiles cannot use this path."""
    plan = cfg.get("local_fixed_return_plan")
    if plan is None:
        return None
    require_live_reference(cfg)
    if (
        cfg.get("task_kind") != "return_training_start_hold"
        or cfg["execution_strategy"] != "strict_fresh"
        or plan["robot_id"] != ROBOT_ID
        or plan["gripper_hold_reference"] != cfg["gripper_hold_reference"]
        or delta(plan["training_start"], cfg["station_pose"])[0] > 1e-9
        or delta(plan["training_start"], cfg["station_pose"])[1] > 1e-6
    ):
        raise ValueError("fixed return profile mismatch")
    points = plan["waypoints"]
    if not isinstance(points, list) or not 1 <= len(points) <= 120:
        raise ValueError("invalid fixed return waypoints")
    previous = plan["expected_start"]
    total = 0.0
    in_workspace(previous, cfg)
    for point in points:
        in_workspace(point, cfg)
        d, a = delta(previous, point)
        if d > 0.020001 or a > 2.400001:
            raise ValueError("fixed return waypoint exceeds bounded segment")
        total += d
        previous = point
    d, a = delta(points[-1], cfg["station_pose"])
    if total > cfg["max_total_path_m"] or d > 1e-9 or a > 1e-6:
        raise ValueError("fixed return path/endpoint mismatch")
    return plan


def gripper_matches_task(held, cfg):
    if not math.isfinite(held):
        return False
    if (
        cfg.get("task_kind") in ("return_training_start_hold", "policy_return_open")
        and "gripper_hold_reference" in cfg
    ):
        return abs(held - cfg["gripper_hold_reference"]) <= 0.01
    return abs(held) <= 0.03


def station_match(pose, cfg):
    """Match paired position/orientation observations, never their bounding box."""
    returning = cfg.get("task_kind") == "policy_return_open"
    references = (
        cfg.get("training_return_references") if returning else cfg.get("placement_references")
    )
    if references and cfg.get("task_kind") in ("right_arm_place_and_hold", "policy_return_open"):
        bounds = np.asarray(cfg["workspace_xyz_m"], float)
        inside = bool(
            np.all(np.asarray(pose[:3]) >= bounds[0]) and np.all(np.asarray(pose[:3]) <= bounds[1])
        )
        poses = np.asarray([r["pose"] for r in references], float)
        current = pose7(pose)
        distances = np.linalg.norm(poses[:, :3] - current[:3], axis=1)
        angles = np.rad2deg(
            (Rotation.from_quat(poses[:, 3:]) * Rotation.from_quat(current[3:]).inv()).magnitude()
        )
        matched = (distances <= cfg["station_tolerance_m"]) & (
            angles <= cfg["station_tolerance_deg"]
        )
        matches = [references[i]["episode"] for i in np.flatnonzero(matched)]
        nearest = int(np.argmin(distances))
        return dict(
            matched=inside and bool(matches),
            supporting_episodes=matches,
            nearest_episode=references[nearest]["episode"],
            distance_m=float(distances[nearest]),
            angle_deg=float(angles[nearest]),
            reference_kind=references[nearest].get("reference_kind", "multi_episode_pre_release"),
            inside_workspace=inside,
        )
    d, a = delta(pose, cfg["station_pose"])
    return dict(
        matched=d <= cfg["station_tolerance_m"] and a <= cfg["station_tolerance_deg"],
        distance_m=d,
        angle_deg=a,
        reference_kind="single_endpoint",
    )


def at_station(pose, held, cfg):
    return bool(station_match(pose, cfg)["matched"] and gripper_matches_task(held, cfg))


def matched_return_reference(pose, cfg):
    """Select withdrawal from the SAME episode as a matched placement reference.

    This selects a completion reference only, never a commanded arm trajectory.
    """
    match = station_match(pose, cfg)
    if not match["matched"] or not match.get("supporting_episodes"):
        raise ValueError("no matched training placement for withdrawal selection")
    episodes = set(match["supporting_episodes"])
    candidates = [r for r in cfg["placement_references"] if r["episode"] in episodes]

    def score(reference):
        d, a = delta(pose, reference["pose"])
        return (d / cfg["station_tolerance_m"]) ** 2 + (a / cfg["station_tolerance_deg"]) ** 2

    selected = min(candidates, key=score)
    if "return_pose" not in selected or not -0.805 <= selected.get("return_gripper", 0) <= -0.70:
        raise ValueError("matched training episode has no verified open return endpoint")
    in_workspace(selected["return_pose"], cfg)
    return dict(selected)


def model_release_reference(cfg):
    """Select an explicit RETURN completion reference, without testing release pose.

    This grants no motion by itself: window() still requires the next model action
    to request opening, and checks its workspace, paired path and gripper limits.
    """
    episode = cfg.get("model_release_return_episode")
    candidates = [r for r in cfg.get("placement_references", []) if r["episode"] == episode]
    if len(candidates) != 1:
        raise ValueError("model release requires one explicit return reference")
    selected = candidates[0]
    if "return_pose" not in selected or not -0.805 <= selected.get("return_gripper", 0) <= -0.70:
        raise ValueError("model release lacks an open return endpoint")
    in_workspace(selected["return_pose"], cfg)
    return dict(selected)


def workflow_state(anchor, cfg):
    """Robot-owned phase, carried only from a feedback-verified completed window."""
    value = anchor.get("workflow", {"phase": "PLACEMENT", "release_reference": None})
    if value.get("phase") not in ("PLACEMENT", "RELEASING", "RETURNING"):
        raise ValueError("invalid coupled workflow phase")
    reference = value.get("release_reference")
    if value["phase"] == "PLACEMENT":
        if reference is not None:
            raise ValueError("placement cannot inherit release authorization")
    elif reference not in cfg.get("placement_references", []):
        raise ValueError("release phase lacks a recorded training reference")
    return dict(value)


def advance_workflow(current, target, held):
    """Call only AFTER arm and gripper endpoint feedback has been verified."""
    updated = dict(current)
    reference = target.get("release_reference")
    grips = target.get("gripper_targets", [])
    verified_opening = bool(
        reference is not None
        and grips
        and grips[-1] < -0.03
        and math.isfinite(held)
        and abs(held - grips[-1]) <= 0.03
    )
    if (
        updated["phase"] == "RELEASING"
        and grips
        and grips[-1] >= -0.03
        and math.isfinite(held)
        and abs(held) <= 0.03
        and abs(held - grips[-1]) <= 0.03
    ):
        # A partial model opening can be followed by a model grip adjustment.
        # Verified closure resumes placement; it is not a completed release.
        updated.update(phase="PLACEMENT", release_reference=None)
    if updated["phase"] == "PLACEMENT" and (held < -0.03 or verified_opening):
        if reference is None:
            raise ValueError("opening feedback without release authorization")
        updated.update(phase="RELEASING", release_reference=reference)
    if updated["phase"] == "RELEASING" and -0.805 <= held <= -0.70:
        updated["phase"] = "RETURNING"
    if updated["phase"] == "RETURNING" and not -0.805 <= held <= -0.70:
        raise ValueError("gripper no longer open during withdrawal")
    return updated


def workflow_return_config(current, held, cfg):
    if current["phase"] != "RETURNING" or not -0.805 <= held <= -0.70:
        return None
    return dict(
        cfg,
        task_kind="policy_return_open",
        station_pose=current["release_reference"]["return_pose"],
        gripper_hold_reference=held,
    )


def clean_return_path_limit(workflow, held, completed_return_windows):
    """A stationary post-release path limit is a clean end, not an emergency."""
    return bool(
        workflow.get("phase") == "RETURNING"
        and -0.805 <= held <= -0.70
        and type(completed_return_windows) is int
        and completed_return_windows >= 1
    )


def model_stationary_intent(
    anchor, request, cfg, phase, *, executable_actions=None, endpoint_limit_m=None
):
    """Recognize a model chunk whose executable prefix ends at the current pose.

    This uses only the model output and measured arm/gripper state.  Placement
    callers may smooth such a prefix to its unchanged model endpoint; returning
    callers may use it as the model's task-complete intent after real withdrawal.
    """
    if phase not in ("PLACEMENT", "RELEASING", "RETURNING"):
        raise ValueError("invalid workflow phase for stationary intent")
    start = pose7(anchor["pose"])
    source = pose7(request["source_pose"])
    source_distance, source_rotation = delta(start, source)
    if source_distance > cfg["hold_translation_tolerance_m"] or source_rotation > 0.02:
        raise ValueError("source observation differs from current anchor")
    targets = checked_chunk(request["targets"])
    actions, _ = station_execution_horizon(start, targets, cfg, phase=phase)
    if executable_actions is not None:
        if type(executable_actions) is not int or not 1 <= executable_actions <= actions:
            raise ValueError("invalid stationary-intent action override")
        actions = executable_actions
    endpoint_distance, endpoint_rotation = delta(start, targets[actions - 1, :7])
    held = float(anchor["end_state"]["right_end_state"]["end_states"][0]["position"])
    gripper_change = float(np.max(np.abs(targets[:actions, 7] - held)))
    endpoint_limit = (
        cfg["model_stationary_endpoint_m"] if endpoint_limit_m is None else endpoint_limit_m
    )
    if (
        type(endpoint_limit) not in (int, float)
        or not math.isfinite(endpoint_limit)
        or not cfg["model_stationary_endpoint_m"] <= endpoint_limit <= 0.08
    ):
        raise ValueError("invalid stationary-intent endpoint limit")
    stationary = bool(
        endpoint_distance <= endpoint_limit
        and endpoint_rotation <= cfg["model_stationary_rotation_deg"]
        and gripper_change <= cfg["model_stationary_gripper_change"]
    )
    return dict(
        stationary=stationary,
        executable_actions=actions,
        endpoint_distance_m=endpoint_distance,
        endpoint_limit_m=endpoint_limit,
        endpoint_rotation_deg=endpoint_rotation,
        max_gripper_change=gripper_change,
    )


class StationArrival:
    """Confirm an idle, settled goal using three distinct advancing feedback frames."""

    def __init__(self):
        self.count = 0
        self.last_stamp = 0

    def update(self, pose, held, stamp, cfg, *, settled, idle):
        if not idle or not settled or stamp <= 0 or not at_station(pose, held, cfg):
            self.count = 0
        elif stamp > self.last_stamp:
            self.count += 1
        elif stamp < self.last_stamp:
            self.count = 0
        self.last_stamp = stamp
        return self.count >= 3


def ages(now_ns, request, cfg, *, require_verification=True):
    age = (now_ns - request["observation_ns"]) / 1e6
    limit = cfg["max_observation_age_ms"]
    if cfg.get("execution_strategy") == "stationary_segmented":
        permit = request.get("stationary_permit", {})
        if (
            permit.get("sequence") != request["sequence"]
            or not permit.get("token")
            or permit.get("token") != request.get("stationary_token")
            or not 0 < permit.get("not_before_ns", 0) <= request["observation_ns"]
        ):
            raise ValueError("missing or mismatched stationary permit")
        if require_verification:
            verification = request.get("stationary_verification", {})
            stamp = verification.get("observation_ns", 0)
            if type(stamp) is not int or stamp <= request["observation_ns"]:
                raise ValueError("stationary verification must use newer sensor data")
            if not 0 <= (now_ns - stamp) / 1e6 <= cfg["max_observation_age_ms"]:
                raise ValueError("stationary verification expired")
            validate_scene_scores(
                verification.get("images", {}),
                cfg.get("scene_comparison_regions"),
                cfg.get("scene_change_policy", "block"),
                cfg.get("head_scene_fraction_limit", 0.01),
            )
        limit = (
            float("inf")
            if cfg.get("unlimited_stationary_wait")
            else cfg["max_stationary_observation_age_ms"]
        )
    if not 0 <= age <= limit:
        raise ValueError(f"prediction expired: {age:.3f} ms")
    return age


def local_work_ms(now_ns, request):
    elapsed = now_ns - request["accepted_ns"]
    waiting = request.get("verification_wait_ns", 0)
    if type(waiting) is not int or not 0 <= waiting <= elapsed:
        raise ValueError("invalid robot-measured verification wait")
    return (elapsed - waiting) / 1e6


def planning_limit_ms(cfg):
    return float("inf") if cfg.get("unlimited_stationary_wait") else cfg["max_planning_ms"]


def comparison_mask(rectangles):
    mask = np.zeros((480, 640), dtype=bool)
    if not isinstance(rectangles, list) or not rectangles:
        raise ValueError("empty scene comparison region")
    for rect in rectangles:
        if not isinstance(rect, list) or len(rect) != 4 or any(type(v) is not int for v in rect):
            raise ValueError("invalid scene comparison rectangle")
        x0, y0, x1, y1 = rect
        if not (0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 480):
            raise ValueError("scene comparison rectangle outside image")
        mask[y0:y1, x0:x1] = True
    if mask.mean() < 0.2:
        raise ValueError("scene comparison region too small")
    return mask


def scene_scores(old, new, rectangles=None):
    if old.shape != new.shape or old.dtype != np.uint8 or new.dtype != np.uint8:
        raise ValueError("stationary image format changed")
    diff = np.abs(old.astype(np.float32) - new.astype(np.float32))
    # Suppress isolated RGB sensor/JPEG speckles, while retaining the raw mean
    # guard against broad lighting changes. Spatial changes still face 1% veto.
    import cv2

    spatial_diff = np.abs(
        cv2.medianBlur(old, 3).astype(np.float32) - cv2.medianBlur(new, 3).astype(np.float32)
    )
    score = {}
    if rectangles is not None:
        if old.shape != (480, 640, 3):
            raise ValueError("scene regions require the configured 640x480 RGB image")
        diff = diff[comparison_mask(rectangles)]
        spatial_diff = spatial_diff[comparison_mask(rectangles)]
        score["comparison_regions"] = rectangles
    score.update(
        mean_abs_8bit=float(diff.mean()),
        fraction_pixels_gt20=float((spatial_diff.max(-1) > 20).mean()),
        raw_fraction_pixels_gt20=float((diff.max(-1) > 20).mean()),
        spatial_filter="median3",
    )
    return score


class SceneChangedError(ValueError):
    """Reject this prediction; a new observation may be tried within the rejection budget."""


def head_scene_fraction_limit(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0.01 <= value <= 0.02:
        raise ValueError("head scene fraction limit must be between 0.01 and 0.02")
    return float(value)


def validate_scene_scores(images, regions=None, policy="block", head_fraction_limit=0.01):
    """Conservative visible-change veto; never a scene safety certificate."""
    if policy not in ("block", "warn"):
        raise ValueError("invalid scene change policy")
    head_limit = head_scene_fraction_limit(head_fraction_limit)
    warnings = []
    if set(images) != {"head_color_rgb", "hand_right_rgb"}:
        raise ValueError("missing stationary camera comparison")
    for name, score in images.items():
        expected = regions[name] if regions is not None else None
        if score.get("comparison_regions") != expected:
            raise ValueError("scene comparison region differs from robot configuration")
        mean, fraction = score.get("mean_abs_8bit"), score.get("fraction_pixels_gt20")
        if (
            type(mean) not in (int, float)
            or type(fraction) not in (int, float)
            or not math.isfinite(mean)
            or not math.isfinite(fraction)
            or not 0 <= mean <= 255
            or not 0 <= fraction <= 1
        ):
            raise ValueError("invalid stationary camera comparison scores")
        limit = head_limit if name == "head_color_rgb" else 0.01
        if mean > 6 or fraction > limit:
            if policy == "block":
                raise SceneChangedError("visible scene changed during stationary inference")
            warnings.append(
                dict(
                    camera=name,
                    reason="visible_scene_changed",
                    mean_abs_8bit=mean,
                    fraction_pixels_gt20=fraction,
                )
            )
    return warnings


class StationaryHold:
    """Robot-local feedback cadence proof; pose/joint guards run at each observation."""

    def __init__(self, settle_ms, max_gap_ms=250):
        self.settle_ns = int(settle_ms * 1e6)
        self.max_allowed_gap_ns = int(max_gap_ms * 1e6)
        self.started_ns = self.last_ns = self.last_stamp = None
        self.samples = 0
        self.max_gap_ns = 0
        self.ready = False

    def observe(self, stamp, now_ns):
        if self.last_ns is not None:
            gap = now_ns - self.last_ns
            if not 0 <= gap <= self.max_allowed_gap_ns:
                if self.ready:
                    raise RuntimeError(
                        "stationary monitor gap exceeded "
                        f"{self.max_allowed_gap_ns / 1e6:g} ms: {gap / 1e6:.3f} ms"
                    )
                self.started_ns = None
                self.samples = 0
            else:
                self.max_gap_ns = max(self.max_gap_ns, gap)
        if self.last_stamp is not None and stamp < self.last_stamp:
            raise RuntimeError("stationary feedback clock went backwards")
        if self.started_ns is None:
            self.started_ns = now_ns
        if self.last_stamp is None or stamp > self.last_stamp:
            self.samples += 1
        self.last_ns, self.last_stamp = now_ns, stamp
        self.ready = self.samples >= 3 and now_ns - self.started_ns >= self.settle_ns
        return self.ready


class EndpointSettler:
    """Require a full stable feedback window before freezing the next hold anchor."""

    def __init__(self, duration_ms=300):
        self.duration_ns = int(duration_ms * 1e6)
        self.samples = deque()
        self.last_stamp = None
        self.evidence = {}

    def observe(self, pose, joints, stamp, now_ns, eligible):
        if self.last_stamp is not None and stamp < self.last_stamp:
            raise RuntimeError("endpoint feedback clock went backwards")
        if not eligible:
            self.samples.clear()
            self.evidence = dict(stable=False, reason="outside endpoint/time gate")
        if self.last_stamp is not None and stamp == self.last_stamp:
            return False
        self.last_stamp = stamp
        if not eligible:
            return False
        if self.samples and now_ns - self.samples[-1][0] > 100_000_000:
            self.samples.clear()
        self.samples.append((now_ns, pose7(pose).copy(), dict(joints)))
        cutoff = now_ns - self.duration_ns
        while len(self.samples) > 1 and self.samples[1][0] <= cutoff:
            self.samples.popleft()
        base_time, base_pose, base_joints = self.samples[0]
        translation = rotation = joint_change = 0.0
        for _, sample_pose, sample_joints in self.samples:
            d, a = delta(base_pose, sample_pose)
            translation, rotation = max(translation, d), max(rotation, a)
            if sample_joints.keys() != base_joints.keys():
                raise ValueError("endpoint joint set changed")
            joint_change = max(
                joint_change,
                max((abs(sample_joints[n] - base_joints[n]) for n in base_joints), default=0.0),
            )
        # Leave 0.05 mm margin below the 0.2 mm pre-send hold-drift bound.
        stable = bool(
            len(self.samples) >= 3
            and now_ns - base_time >= self.duration_ns
            and translation <= 0.00015
            and rotation <= 0.01
            and joint_change <= 0.0001
        )
        self.evidence = dict(
            stable=stable,
            samples=len(self.samples),
            duration_ms=(now_ns - base_time) / 1e6,
            translation_m=translation,
            rotation_deg=rotation,
            joint_change_rad=joint_change,
        )
        return stable


def validate_request(request, domain, sequence, last_stamp):
    if request.get("robot_id") != ROBOT_ID or request.get("clock_domain") != domain:
        raise ValueError("robot/clock mismatch")
    if type(request.get("sequence")) is not int or request["sequence"] != sequence:
        raise ValueError("duplicate/out-of-order request; never resend")
    stamp = request.get("observation_ns")
    if type(stamp) is not int or stamp <= last_stamp:
        raise ValueError("a new sensor observation is required for each cycle")
    pose7(request["source_pose"])
    checked_chunk(request["targets"])


def station_execution_horizon(start, targets, cfg, *, phase=None):
    """Shorten a prediction before its path approaches the station reference.

    Check entire XYZ segments, including ones whose endpoints skip across the
    near zone. Unexecuted model rows are discarded and require a fresh image.
    This reference is a proximity estimate, not a visual seating detector.
    """
    if not cfg.get("adaptive_station_horizon", False):
        return cfg["max_actions"], None
    center = np.asarray(cfg["station_pose"][:3], float)
    path = np.vstack([start[:3], targets[: cfg["max_actions"], :3]])
    a, vector = path[:-1], np.diff(path, axis=0)
    fraction = np.clip(
        np.sum((center - a) * vector, axis=1) / np.maximum(np.sum(vector * vector, axis=1), 1e-20),
        0,
        1,
    )
    distance = float(np.min(np.linalg.norm(a + fraction[:, None] * vector - center, axis=1)))
    if phase == "RETURNING":
        return cfg["return_station_actions"], distance
    if phase == "RELEASING":
        return cfg["placement_release_actions"], distance
    if phase == "PLACEMENT":
        # Use the full model chunk while the complete predicted path remains
        # outside the near-station zone.  As soon as any segment approaches the
        # station, shorten to H8 so the next action uses a fresh image.
        return (
            cfg["placement_release_actions"]
            if distance <= cfg["station_near_radius_m"]
            else cfg["max_actions"]
        ), distance
    if distance <= cfg["station_close_radius_m"]:
        return cfg["station_close_actions"], distance
    if distance <= cfg["station_near_radius_m"]:
        return cfg["station_near_actions"], distance
    return cfg["max_actions"], distance


def execution_dynamics_fraction(phase, station_distance, has_release_reference, cfg):
    """Use phase-specific dynamics so the real arm can track the checked path."""
    if phase == "RETURNING":
        return float(cfg["return_joint_dynamics_fraction"]), True
    near_release = phase == "RELEASING" or (
        phase == "PLACEMENT"
        and (
            has_release_reference
            or (station_distance is not None and station_distance <= cfg["station_near_radius_m"])
        )
    )
    return (
        float(cfg["placement_release_joint_dynamics_fraction"]) if near_release else 1.0,
        near_release,
    )


def window(anchor, request, cfg):
    """Consume a contiguous prefix; reobserve after it, never execute a stale tail."""
    if anchor["aid"] != ROBOT_ID:
        raise ValueError("wrong anchor robot")
    start = pose7(anchor["pose"])
    d, a = delta(start, request["source_pose"])
    if d > cfg["hold_translation_tolerance_m"] or a > 0.02:
        raise ValueError("source observation differs from current anchor")
    in_workspace(start, cfg)
    held = float(anchor["end_state"]["right_end_state"]["end_states"][0]["position"])
    workflow = workflow_state(anchor, cfg) if cfg.get("coupled_workflow") else None
    released = workflow is not None and workflow["phase"] != "PLACEMENT"
    if not (released and -0.805 <= held <= 0.02) and not gripper_matches_task(held, cfg):
        raise ValueError("gripper must remain held")
    targets = checked_chunk(request["targets"])
    execution_actions, station_distance = station_execution_horizon(
        start,
        targets,
        cfg,
        phase=workflow["phase"] if workflow is not None else None,
    )
    # Upcoming model release indicates the placement approach. Reobserve after
    # each current action; never jump ahead to that future release prediction.
    approach_reobserve = (
        cfg.get("reobserve_before_predicted_release", False)
        and workflow is not None
        and workflow["phase"] == "PLACEMENT"
        and any(row[7] < -0.03 for row in targets)
    )
    path, previous, length, boundary = [], start, 0.0, None
    coupled = cfg.get("coupled_window", False)
    prior_grip = held
    release_reference = workflow["release_reference"] if released else None
    count = 0
    partial = None
    samples_per_action = cfg["interpolation_substeps_per_model_action"]
    adaptive_sampling = autonomous_model_workflow(cfg) and not cfg.get("full_h16")
    if adaptive_sampling:
        # Preserve the model rows, their endpoints and arm/gripper pairing.
        # A long withdrawal row needs more samples, not a larger allowed step.
        poses = [start, *targets[:execution_actions, :7]]
        steps = [delta(a, b) for a, b in zip(poses, poses[1:])]
        samples_per_action = max(
            samples_per_action,
            math.ceil(max(d for d, _ in steps) / cfg["max_interpolated_translation_m"]),
            math.ceil(max(a for _, a in steps) / cfg["max_interpolated_rotation_deg"]),
        )
        # This field is attached only by the robot planner when a denser IK
        # path is needed. The network handler removes any client value.
        refined = request.get("robot_interpolation_substeps", samples_per_action)
        if type(refined) is not int or not samples_per_action <= refined <= 256:
            raise ValueError("invalid robot interpolation refinement")
        samples_per_action = refined
    if cfg.get("subdivide_model_rotation", False):
        # Equal sampling density for every model row preserves the shared arm /
        # gripper clock. All samples belong to one continuous GDK packet.
        poses = [start, *targets[:execution_actions, :7]]
        largest = max(delta(a, b)[1] for a, b in zip(poses, poses[1:]))
        samples_per_action = max(
            samples_per_action,
            math.ceil(largest / cfg["max_interpolated_rotation_deg"]),
        )
        if samples_per_action > 256:
            raise ValueError("rotation subdivision exceeds bounded packet size")
    for i, row in enumerate(targets[:execution_actions]):
        # End a closed prefix BEFORE opening, so release starts from a new image.
        # Once releasing, execute only the first paired model action per image.
        release_reobserve = (
            cfg.get("reobserve_each_release_action", False)
            and workflow is not None
            and workflow["phase"] != "RETURNING"
            and (workflow["phase"] == "RELEASING" or row[7] < -0.03)
        )
        if release_reobserve and count:
            boundary = dict(index=i, reason="release_reobserve")
            break
        candidate_reference = release_reference
        d, a = delta(previous, row[:7])
        _, rotation_from_start = delta(start, row[:7])
        reason = None
        if (
            cfg.get("task_kind") == "policy_return_open"
            or (workflow is not None and workflow["phase"] == "RETURNING")
        ) and not -0.805 <= row[7] <= -0.70:
            reason = "model_gripper_not_open_during_return"
        elif coupled and (row[7] < -0.785 - 1e-6 or row[7] > 0.02):
            reason = "invalid_coupled_gripper"
        elif (
            coupled
            and cfg.get("release_position_gate") != "model_output"
            and row[7] > prior_grip + 0.03
        ):
            reason = "coupled_reclosing_not_supported"
        elif (
            coupled
            and cfg.get("require_two_end_seating", False)
            and row[7] < -0.03
            and (workflow is None or workflow["phase"] == "PLACEMENT")
        ):
            # No calibrated visual seating detector is connected yet. Never
            # substitute a model-open prediction, a pose match, or a client flag
            # for verified bilateral seating. Do not run withdrawal while held.
            reason = "two_end_visual_verification_not_configured"
        elif coupled and row[7] < -0.03 and release_reference is None:
            try:
                candidate_reference = (
                    model_release_reference(cfg)
                    if cfg.get("release_position_gate") == "model_output"
                    else matched_return_reference(previous, cfg)
                )
            except ValueError:
                reason = "release_intent_before_station"
        elif (
            not coupled
            and cfg.get("task_kind") != "policy_return_open"
            and abs(row[7] - held) > 0.03
        ):
            reason = "release_intent_before_station"
        if reason is None and (
            length + d > cfg["max_window_path_m"]
            or (
                not cfg.get("full_h16")
                and d / samples_per_action > cfg["max_interpolated_translation_m"]
            )
        ):
            reason = "window_translation_limit"
        if reason is None and (
            rotation_from_start > cfg["max_window_rotation_deg"]
            or a / samples_per_action > cfg["max_interpolated_rotation_deg"] + 1e-10
        ):
            reason = "window_rotation_limit"
        try:
            in_workspace(row[:7], cfg)
        except ValueError:
            if reason in (None, "window_translation_limit", "window_rotation_limit"):
                reason = "workspace_limit"
        fraction = 1.0
        if (
            i == 0
            and (
                reason in ("window_translation_limit", "window_rotation_limit")
                or (reason == "workspace_limit" and cfg.get("split_workspace_prefix", False))
            )
            and cfg.get("split_first_target", False)
            and (
                not coupled
                or (
                    abs(held) <= 0.03
                    and abs(row[7] - held) <= 0.03
                    and (workflow is None or workflow["phase"] == "PLACEMENT")
                )
                or (
                    workflow is not None
                    and workflow["phase"] == "RETURNING"
                    and -0.805 <= held <= -0.70
                    and -0.805 <= row[7] <= -0.70
                )
            )
            and d <= cfg["max_first_target_distance_m"]
            and rotation_from_start
            <= cfg.get("max_first_target_rotation_deg", cfg["max_window_rotation_deg"])
        ):
            # Execute only a bounded prefix of the first segment, then discard its remainder.
            fraction = min(
                1.0,
                min(
                    cfg["max_window_path_m"],
                    samples_per_action * cfg["max_interpolated_translation_m"],
                )
                / d
                if d
                else 1.0,
                min(
                    cfg["max_window_rotation_deg"],
                    samples_per_action * cfg["max_interpolated_rotation_deg"],
                )
                / a
                if a
                else 1.0,
            )
            workspace_prefix = reason == "workspace_limit"
            if workspace_prefix:
                bounds = np.asarray(cfg["workspace_xyz_m"], float)
                for axis in range(3):
                    step = row[axis] - previous[axis]
                    if row[axis] > bounds[1, axis] and step > 0:
                        fraction = min(fraction, (bounds[1, axis] - 0.001 - previous[axis]) / step)
                    elif row[axis] < bounds[0, axis] and step < 0:
                        fraction = min(fraction, (bounds[0, axis] + 0.001 - previous[axis]) / step)
                if fraction <= 0 or d * fraction < 0.001:
                    boundary = dict(index=i, reason="workspace_limit_no_progress")
                    break
            partial = dict(
                workspace_prefix=workspace_prefix,
                index=0,
                fraction=fraction,
                original_target=row.tolist(),
                original_distance_m=d,
                original_rotation_deg=a,
                remainder_discarded=True,
            )
            reason = None
        if reason:
            boundary = dict(index=i, reason=reason)
            break
        # Do not retain authorization from a target removed by a path/workspace limit.
        release_reference = candidate_reference
        u = np.arange(1, samples_per_action + 1) / samples_per_action * fraction
        quats = Slerp([0, 1], Rotation.from_quat([previous[3:], row[3:7]]))(u).as_quat()
        goal_grip = max(-0.785, float(row[7])) if coupled else held
        path.extend(
            [
                *(previous[:3] + f * (row[:3] - previous[:3])),
                *q,
                prior_grip + f * (goal_grip - prior_grip),
            ]
            for f, q in zip(u, quats)
        )
        prior_grip = goal_grip
        previous = np.asarray(path[-1][:7])
        length += d * fraction
        count += 1
        if partial is not None or release_reobserve or approach_reobserve:
            break
    # A later rotation jump may end an adaptive short window at an already
    # checked model row. Never interpolate towards the rejected row or retain
    # its gripper/release authorization. The stale tail requires a new image.
    rotation_prefix = bool(
        cfg.get("adaptive_station_horizon")
        and execution_actions < 16
        and 0 < count < execution_actions
        and partial is None
        and boundary is not None
        and boundary["reason"] == "window_rotation_limit"
    )
    if cfg.get("full_h16") and (
        partial is not None or (count != execution_actions and not rotation_prefix)
    ):
        raise ValueError(
            f"full_h16_rejected: accepted={count}/{execution_actions}; boundary={boundary}; no prefix may execute"
        )
    if not count:
        raise ValueError(boundary["reason"])
    stationary_smoothing = None
    if request.get("robot_smooth_stationary_intent"):
        stationary_smoothing = model_stationary_intent(
            anchor,
            request,
            cfg,
            workflow["phase"] if workflow is not None else "PLACEMENT",
            executable_actions=count,
            endpoint_limit_m=cfg["startup_smoothing_endpoint_m"],
        )
        if (
            not stationary_smoothing["stationary"]
            or count != stationary_smoothing["executable_actions"]
        ):
            raise ValueError("stationary-intent smoothing does not match executable prefix")
        original_path_m = length
        endpoint = np.asarray(path[-1], float)
        sample_count = len(path)
        u = np.arange(1, sample_count + 1) / sample_count
        quats = Slerp([0, 1], Rotation.from_quat([start[3:], endpoint[3:7]]))(u).as_quat()
        path = [
            [
                *(start[:3] + f * (endpoint[:3] - start[:3])),
                *q,
                held + f * (endpoint[7] - held),
            ]
            for f, q in zip(u, quats)
        ]
        length = stationary_smoothing["endpoint_distance_m"]
        stationary_smoothing.update(
            applied=True,
            original_model_path_m=original_path_m,
            smoothed_path_m=length,
        )
    result = dict(
        trajectory=path,
        samples_per_action=samples_per_action,
        action_count=count,
        model_indices=list(range(count)),
        fully_reached_model_indices=[] if partial else list(range(count)),
        partial_model_target=partial,
        discarded_indices=list(range(count, 16)),
        boundary=boundary,
        discarded_reason="fresh observation and replanning after verified endpoint",
        path_m=length,
        nominal_duration_s=count / 10,
        prediction_actions=16,
        requested_horizon_actions=execution_actions,
        execution_horizon_actions=count,
        rotation_prefix_reobserve=rotation_prefix,
        predicted_station_distance_m=station_distance,
        gripper_commands=0,
    )
    if stationary_smoothing is not None:
        result["model_stationary_smoothing"] = stationary_smoothing
    if coupled:
        result.update(
            coupled_window=True,
            release_reference=release_reference,
            gripper_targets=[p[7] for p in path],
        )
    return result


def check_execution_tracking(cartesian_distance_m, joint_distance_rad, rotation_deg, cfg):
    """Validate measurements without aborting full H8/H16 inference on tracking lag.

    Joint and Cartesian path distances remain diagnostics during full inference.
    Workspace, native controller faults, collision protection, and final endpoint
    convergence are enforced separately. Legacy non-H16 execution retains the
    tighter path checks.
    """
    values = (cartesian_distance_m, joint_distance_rad, rotation_deg)
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise RuntimeError("non-finite or negative execution tracking measurement")
    diagnostic_only = cfg.get("full_h16") or cfg.get("tracking_deviation_diagnostic_only", False)
    if not diagnostic_only and joint_distance_rad > 0.005:
        raise RuntimeError(
            f"maximum single-joint trajectory deviation {joint_distance_rad:.6f} rad "
            "exceeds 0.005 rad"
        )
    if rotation_deg > cfg["max_window_rotation_deg"] + 0.3:
        raise RuntimeError(f"execution rotation envelope exceeded: {rotation_deg:.6f} deg")
    if not diagnostic_only and cartesian_distance_m > 0.001:
        raise RuntimeError(f"Cartesian path deviation {cartesian_distance_m:.6f} m exceeds 0.001 m")


def coupled_gripper_tracking(feedback, targets, cfg):
    """Report tracking deviation separately from endpoint and hardware health.

    H4's diagnostic tracking policy applies to the paired effector as well as
    the arm. A transient position deviation never verifies an endpoint: the
    caller must still wait for actual gripper, arm and sender completion.
    """
    actual = float(feedback["position"])
    values = [float(value) for value in targets]
    if not values or not all(math.isfinite(value) for value in [actual, *values]):
        raise RuntimeError("invalid coupled gripper feedback or targets")
    if not -0.805 <= actual <= 0.02:
        raise RuntimeError("invalid coupled gripper feedback")
    error_code = int(feedback.get("err_code", feedback.get("error_code", 0)))
    if error_code:
        raise RuntimeError(f"right gripper hardware error_code={error_code}")
    lower, upper = min(values) - 0.03, max(values) + 0.03
    exceeded = actual < lower or actual > upper
    diagnostic = bool(cfg.get("full_h16") or cfg.get("tracking_deviation_diagnostic_only", False))
    if exceeded and not diagnostic:
        raise RuntimeError(
            "coupled gripper trajectory envelope exceeded: "
            f"actual={actual:.6f}, lower={lower:.6f}, upper={upper:.6f}"
        )
    return dict(
        actual_position=actual,
        target_position=values[-1],
        endpoint_error=abs(actual - values[-1]),
        envelope_min=lower,
        envelope_max=upper,
        envelope_exceeded=exceeded,
        diagnostic_only=diagnostic,
    )


def retime(points, q0, joint_config, count, cfg):
    q, q0 = np.asarray(points, float), np.asarray(q0, float)
    configured_substeps = cfg.get("interpolation_substeps_per_model_action", 8)
    actual_substeps = len(q) // count if type(count) is int and count > 0 else 0
    if (
        type(count) is not int
        or not 1 <= count <= 16
        or q.ndim != 2
        or q.shape[1] != 7
        or len(q) % count != 0
        or not configured_substeps
        <= actual_substeps
        <= (256 if cfg.get("subdivide_model_rotation") or autonomous_model_workflow(cfg)
            else configured_substeps)
        or q0.shape != (7,)
        or not np.isfinite(q).all()
        or not np.isfinite(q0).all()
    ):
        raise ValueError("invalid joint path")
    joints = {j["name"]: j for group in joint_config["joints"] for j in group}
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
        raise ValueError("invalid controller limits")
    if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
        raise ValueError("joint position limit")

    def fractions(duration):
        dt = duration / len(q)
        v = np.diff(np.vstack([q0, q, q[-1]]), axis=0) / dt
        a = np.diff(np.vstack([np.zeros(7), v, np.zeros(7)]), axis=0) / dt
        return float(np.max(np.abs(v) / vl)), float(np.max(np.abs(a) / al))

    training_hz = float(cfg.get("training_hz", 10.0))
    nominal_duration = count / training_hz
    if cfg.get("interpolation_substeps_use_training_period", False):
        control_period = float(cfg.get("interpolation_control_period_s", 1.0 / training_hz))
        nominal_duration = count * actual_substeps * control_period
    native_timing = cfg.get("trajectory_timing_mode") == "training_rate_with_physical_limits"
    duration = nominal_duration if native_timing else max(0.5, nominal_duration)
    v, a = fractions(duration)
    fraction = (
        float(cfg.get("native_joint_dynamics_fraction", 1.0))
        if native_timing
        else cfg["max_joint_dynamics_fraction"]
    )
    if native_timing and not 0 < fraction <= 1.0:
        raise ValueError("invalid native joint dynamics fraction")
    scale = max(1, v / fraction, math.sqrt(a / fraction))
    if scale > 1:
        duration = math.ceil(duration * scale * 1.05 / 0.005) * 0.005
    elif native_timing:
        duration = nominal_duration
    else:
        duration = math.ceil(duration * 1.05 / 0.005) * 0.005
    v, a = fractions(duration)
    if duration > cfg["max_duration_s"] or max(v, a) > fraction:
        raise ValueError(
            "trajectory cannot meet configured duration/rate limits: "
            f"required_duration_s={duration:.3f}, "
            f"max_duration_s={cfg['max_duration_s']:.3f}, "
            f"velocity_fraction={v:.6f}, acceleration_fraction={a:.6f}"
        )
    return dict(
        duration_s=duration,
        nominal_duration_s=nominal_duration,
        timing_mode=cfg.get("trajectory_timing_mode", "rate_limited"),
        stretched_for_physical_limits=duration > nominal_duration + 1e-9,
        velocity_fraction=v,
        acceleration_fraction=a,
        configured_dynamics_fraction=fraction,
    )


def retime_gripper(current, targets, duration, cfg):
    """Keep the model clock unless the configured physical tool limits require stretching."""
    values = np.asarray([current, *targets], float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("invalid gripper path")
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("invalid trajectory duration")
    steps = len(values) - 1
    velocity_limit = float(cfg["right_gripper_velocity_limit_rad_s"])
    acceleration_limit = float(cfg["right_gripper_acceleration_limit_rad_s2"])

    def fractions(candidate):
        dt = candidate / steps
        velocity = np.diff(values) / dt
        acceleration = np.diff(np.r_[0.0, velocity, 0.0]) / dt
        return (
            float(np.max(np.abs(velocity)) / velocity_limit),
            float(np.max(np.abs(acceleration)) / acceleration_limit),
        )

    velocity_fraction, acceleration_fraction = fractions(duration)
    scale = max(1.0, velocity_fraction, math.sqrt(acceleration_fraction))
    stretched = duration
    if scale > 1.0:
        stretched = math.ceil(duration * scale * 1.05 / 0.005) * 0.005
        velocity_fraction, acceleration_fraction = fractions(stretched)
    return {
        "duration_s": stretched,
        "gripper_velocity_fraction": velocity_fraction,
        "gripper_acceleration_fraction": acceleration_fraction,
        "gripper_stretched_for_physical_limits": stretched > duration + 1e-9,
    }


class Progress:
    """Protocol progress and task success require measured completion, never ACK."""

    def __init__(self):
        self.sequence = 0
        self.last_stamp = 0
        self.pending = None
        self.completed = 0
        self.latched = False

    def accept(self, request, domain):
        if self.pending is not None or self.latched:
            raise ValueError("busy or fault latched")
        validate_request(request, domain, self.sequence, self.last_stamp)
        self.pending = request["sequence"]
        self.last_stamp = request["observation_ns"]

    def finish(self, *, verified, shadow=False, rejected=False, skipped=False):
        if self.pending is None or self.latched:
            raise ValueError("no pending request")
        if verified is not True and not shadow and not rejected and not skipped:
            self.latched = True
            raise ValueError("endpoint verification required")
        self.completed += int(verified is True and not shadow and not rejected)
        self.pending = None
        self.sequence += 1


def model_release_ready(pose, held, target, cfg):
    """A model opening intent at the configured placement pose starts progressive release."""
    return (
        cfg.get("task_kind") == "right_arm_place_and_hold"
        and len(target) == 8
        and np.isfinite(target).all()
        and -0.805 <= target[7] < held - 0.03
        and at_station(pose, held, cfg)
    )


def progressive_gripper_target(target, held):
    """Use only the next model target; never skip ahead to an open future frame."""
    if not math.isfinite(target) or not math.isfinite(held) or not -0.805 <= target <= 0.02:
        raise ValueError("invalid model gripper target")
    target = max(-0.785, target)
    if target >= held - 0.03:
        raise ValueError("model has not requested further opening; no retry or forced full-open")
    return target


def stop_after_prediction_rejection(error, count, cfg):
    """Bounded fresh reobservation; never retry or execute a rejected action."""
    if autonomous_model_workflow(cfg) and recoverable_prediction_rejection(error):
        # No action was sent. Obtain a new observation instead of treating a
        # prediction veto as a controller fault. The session deadline remains.
        return False
    if count >= cfg["max_rejections"]:
        return True
    if "release_intent" in str(error):
        return not (
            cfg.get("require_model_release_at_station") is True
            and cfg.get("task_kind") == "right_arm_place_and_hold"
        )
    return False
