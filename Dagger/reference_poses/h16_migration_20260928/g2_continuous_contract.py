"""Bounded receding-horizon placement-and-hold contract; no hardware imports."""

from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


try:
    from g2_groot_window_core import RIGHT_JOINTS, ROBOT_ID, checked_chunk
except ModuleNotFoundError:
    from agibot.tools.g2_groot_window_core import RIGHT_JOINTS, ROBOT_ID, checked_chunk


# Continuous pre-send tolerance; execution tracking limits are separate.
HOLD_TRANSLATION_M = 0.0002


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
    coupled = value.setdefault("coupled_window", False)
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
    first_rotation = value.setdefault("max_first_target_rotation_deg", value["max_window_rotation_deg"])
    if type(first_rotation) not in (int, float) or not math.isfinite(first_rotation) or not 0 < first_rotation <= 6:
        raise ValueError("invalid first target rotation bound")
    settle_timeout = value.setdefault("max_endpoint_settle_s", 1.5)
    if (
        type(settle_timeout) not in (int, float)
        or not math.isfinite(settle_timeout)
        or not 0.5 <= settle_timeout <= 3.0
    ):
        raise ValueError("invalid endpoint settling timeout")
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
            ("stationary_settle_ms", 300, 1000),
        ):
            x = value.get(key)
            if type(x) not in (int, float) or not math.isfinite(x) or not low <= x <= high:
                raise ValueError("invalid stationary setting: " + key)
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
    for key, cap in (
        ("max_window_path_m", 0.03),
        ("max_window_rotation_deg", 3),
        # Coupled windows contain up to 16 model steps. Retiming keeps the
        # existing rate caps; a short wall-clock cap must not force acceleration.
        ("max_duration_s", 10 if coupled else 3),
        ("max_observation_age_ms", 650),
        (
            "max_planning_ms",
            2000
            if strategy == "stationary_segmented"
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
    references = cfg.get("training_return_references") if returning else cfg.get("placement_references")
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
                verification.get("images", {}), cfg.get("scene_comparison_regions"),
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
            warnings.append(dict(camera=name, reason="visible_scene_changed",
                                 mean_abs_8bit=mean, fraction_pixels_gt20=fraction))
    return warnings


class StationaryHold:
    """Robot-local feedback cadence proof; pose/joint guards run at each observation."""

    def __init__(self, settle_ms):
        self.settle_ns = int(settle_ms * 1e6)
        self.started_ns = self.last_ns = self.last_stamp = None
        self.samples = 0
        self.max_gap_ns = 0
        self.ready = False

    def observe(self, stamp, now_ns):
        if self.last_ns is not None:
            gap = now_ns - self.last_ns
            if not 0 <= gap <= 100_000_000:
                if self.ready:
                    raise RuntimeError("stationary monitor gap exceeded 100 ms")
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


def window(anchor, request, cfg):
    """Consume a contiguous prefix; reobserve after it, never execute a stale tail."""
    if anchor["aid"] != ROBOT_ID:
        raise ValueError("wrong anchor robot")
    start = pose7(anchor["pose"])
    d, a = delta(start, request["source_pose"])
    if d > HOLD_TRANSLATION_M or a > 0.02:
        raise ValueError("source observation differs from current anchor")
    in_workspace(start, cfg)
    held = float(anchor["end_state"]["right_end_state"]["end_states"][0]["position"])
    workflow = workflow_state(anchor, cfg) if cfg.get("coupled_workflow") else None
    released = workflow is not None and workflow["phase"] != "PLACEMENT"
    if not (released and -0.805 <= held <= 0.02) and not gripper_matches_task(held, cfg):
        raise ValueError("gripper must remain held")
    targets = checked_chunk(request["targets"])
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
    for i, row in enumerate(targets[: cfg["max_actions"]]):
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
        elif coupled and row[7] > prior_grip + 0.03:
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
        if reason is None and (length + d > cfg["max_window_path_m"] or d / 8 > 0.0032):
            reason = "window_translation_limit"
        if reason is None and (rotation_from_start > cfg["max_window_rotation_deg"] or a / 8 > 0.3):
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
            and rotation_from_start <= cfg.get("max_first_target_rotation_deg", cfg["max_window_rotation_deg"])
        ):
            # Execute only a bounded prefix of the first segment, then discard its remainder.
            fraction = min(
                1.0,
                min(cfg["max_window_path_m"], 8 * 0.0032) / d if d else 1.0,
                min(cfg["max_window_rotation_deg"], 8 * 0.3) / a if a else 1.0,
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
        u = np.arange(1, 9) / 8 * fraction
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
    if not count:
        raise ValueError(boundary["reason"])
    result = dict(
        trajectory=path,
        action_count=count,
        model_indices=list(range(count)),
        fully_reached_model_indices=[] if partial else list(range(count)),
        partial_model_target=partial,
        discarded_indices=list(range(count, 16)),
        boundary=boundary,
        discarded_reason="fresh observation and replanning after verified endpoint",
        path_m=length,
        nominal_duration_s=count / 10,
        gripper_commands=0,
    )
    if coupled:
        result.update(
            coupled_window=True,
            release_reference=release_reference,
            gripper_targets=[p[7] for p in path],
        )
    return result


def retime(points, q0, joint_config, count, cfg):
    q, q0 = np.asarray(points, float), np.asarray(q0, float)
    if (
        q.shape != (8 * count, 7)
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

    duration = max(0.5, count / 10)
    v, a = fractions(duration)
    duration = math.ceil(duration * max(1, v / 0.05, math.sqrt(a / 0.05)) * 1.05 / 0.005) * 0.005
    v, a = fractions(duration)
    if duration > cfg["max_duration_s"] or max(v, a) > 0.05:
        raise ValueError(
            "trajectory cannot meet configured duration/rate limits: "
            f"required_duration_s={duration:.3f}, "
            f"max_duration_s={cfg['max_duration_s']:.3f}, "
            f"velocity_fraction={v:.6f}, acceleration_fraction={a:.6f}"
        )
    return dict(duration_s=duration, velocity_fraction=v, acceleration_fraction=a)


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

    def finish(self, *, verified, shadow=False, rejected=False):
        if self.pending is None or self.latched:
            raise ValueError("no pending request")
        if verified is not True and not shadow and not rejected:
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
    if count >= cfg["max_rejections"]:
        return True
    if "release_intent" in str(error):
        return not (
            cfg.get("require_model_release_at_station") is True
            and cfg.get("task_kind") == "right_arm_place_and_hold"
        )
    return False
