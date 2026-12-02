#!/usr/bin/env python3
"""Persistent local IK, sender, feedback monitor and independent stop watchdog."""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import socket
import socketserver
import threading
import time
import uuid

from g2_abs_joint_micro_test import (
    CONFIG,
    MODEL,
    RIGHT_JOINTS,
    SRDF,
    digest,
    point_to_path,
    point_to_path_max_axis,
    pose_array,
    pose_delta,
    read_feedback,
    wait_fresh_feedback,
)
from g2_continuous_contract import (
    HOLD_TRANSLATION_M,
    ROBOT_ID,
    EndpointSettler,
    Progress,
    StationArrival,
    StationaryHold,
    advance_workflow,
    ages,
    autonomous_model_workflow,
    check_execution_tracking,
    clean_return_path_limit,
    controller_reported_collision,
    coupled_gripper_tracking,
    execution_dynamics_fraction,
    fixed_return_plan,
    in_workspace,
    joint_step_prediction_rejection,
    local_work_ms,
    model_stationary_intent,
    model_release_ready,
    planning_limit_ms,
    profile,
    require_live_reference,
    retime,
    retime_gripper,
    station_match,
    stop_after_prediction_rejection,
    watchdog_failure_reason,
    window,
    workflow_return_config,
)
from g2_collision_config_reader import MonitoredRobot
from g2_gdk_coupled_packet import coupled_actions
from g2_groot_breakpoint_micro_test import SafeStopChannel, atomic_write

# Load the image client (including OpenCV) before any monitor/watchdog is armed.
from g2_groot_live_observation_client import _request as local_observation_request
from g2_groot_single_step_test import MonitorStopChannel, save
from g2_ptp_clock import PTPClock
from g2_faststart_preflight_gate import ControllerCheckGate, RUNTIME_VARIANT
from g2_operator_placement_gate import (
    OperatorPlacementGate, discard_release_prediction, validate_operator_execution_profile,
)
import numpy as np
import yaml


RUNTIME_FRESH_FEEDBACK_WAIT_S = 0.3
RUNTIME_FRESH_FEEDBACK_POLL_S = 0.01
EXECUTOR_MAX_FRAME_BYTES = 65536
EXECUTOR_IDLE_TIMEOUT_S = 10.0
COMPACT_PROFILE_KEYS = (
    "execution_strategy", "coupled_workflow", "unlimited_stationary_wait", "task_kind",
    "gripper_hold_reference", "scene_comparison_regions", "record_release_observations",
    "max_duration_s", "scene_change_policy", "head_scene_fraction_limit",
    "native_collision_detection_enabled", "operator_placement_confirmation",
    "operator_confirmation_timeout_s", "max_observation_age_ms",
    "release_position_gate",
)


def immutable_asset_identity(path, *, include_hash=True):
    resolved = Path(path).resolve()
    stat = resolved.stat()
    identity = dict(
        resolved=str(resolved),
        dev=stat.st_dev,
        ino=stat.st_ino,
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        ctime_ns=stat.st_ctime_ns,
    )
    if include_hash:
        identity["sha256"] = digest(resolved)
    return identity


def executor_info(state, *, compact=False):
    """Select small metadata before JSON serialization; legacy info is unchanged."""
    if not compact:
        return dict(state)
    reply = {key: value for key, value in state.items() if key != "profile"}
    reply["profile"] = {key: state["profile"][key] for key in COMPACT_PROFILE_KEYS
                        if key in state.get("profile", {})}
    return reply


def wait_for_session_arm(execute, requests, tick, stop, *, controller_preflight=None):
    """Only execution waits for START; passive shadow has no arming operation."""
    if not execute:
        return False
    while True:
        tick()
        try:
            request = requests.get_nowait()
        except queue.Empty:
            stop.wait(.02)
            continue
        if request.get("op") == "prepare_controller" and controller_preflight is not None:
            controller_preflight.process(request)
            continue
        if request.get("op") != "arm_session":
            raise RuntimeError("unexpected request before executor arm")
        return True


def serve_executor_frames(connection, reader, writer, dispatch, *, idle_timeout_s=EXECUTOR_IDLE_TIMEOUT_S):
    """Sequential newline JSON RPC; a frame is dispatched at most once.

    Request limits include the newline. Invalid framing closes the connection
    without dispatching an incomplete/oversized frame. Lost replies and idle
    disconnects never cause a request to be dispatched or replayed again.
    """
    connection.settimeout(idle_timeout_s)
    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    while True:
        try:
            raw = reader.readline(EXECUTOR_MAX_FRAME_BYTES + 1)
        except (OSError, TimeoutError):
            return
        if not raw:
            return
        invalid_frame = len(raw) > EXECUTOR_MAX_FRAME_BYTES or not raw.endswith(b"\n")
        try:
            if invalid_frame:
                raise ValueError("invalid request frame")
            request = json.loads(raw)
            if not isinstance(request, dict):
                raise ValueError("executor request must be a JSON object")
            reply = dispatch(request)
        except Exception as error:
            reply = dict(status="ERROR", error=str(error))
        try:
            writer.write(json.dumps(reply, allow_nan=False).encode() + b"\n")
            writer.flush()
        except (OSError, TimeoutError):
            return
        if invalid_frame:
            return


def feedback_for_task(robot, tf, clock, cfg):
    collision_policy = dict(
        native_collision_required=cfg.get("native_collision_detection_enabled", True)
    )
    if cfg.get("coupled_window"):
        return read_feedback(robot, tf, clock, coupled_gripper=True, **collision_policy)
    if (
        cfg.get("task_kind") in ("return_training_start_hold", "policy_return_open")
        and "gripper_hold_reference" in cfg
    ):
        return read_feedback(
            robot,
            tf,
            clock,
            gripper_reference=cfg["gripper_hold_reference"],
            **collision_policy,
        )
    return read_feedback(robot, tf, clock, **collision_policy)


def wait_task_feedback(robot, tf, clock, cfg, *, on_stale=None):
    """Reacquire fresh robot feedback without relaxing the 100 ms action limit."""
    return wait_fresh_feedback(
        lambda: feedback_for_task(robot, tf, clock, cfg),
        timeout_s=RUNTIME_FRESH_FEEDBACK_WAIT_S,
        poll_interval_s=RUNTIME_FRESH_FEEDBACK_POLL_S,
        on_stale=on_stale,
    )


def passive_feedback(robot, tf):
    """Read pose/joints/end state while disarmed; do not judge controller mode."""
    joints = robot.get_joint_states()
    ends = robot.get_end_state()
    pose = pose_array(tf.get_tf_from_base_link("arm_r_end_link"))
    stamp = min(
        int(joints["timestamp"]),
        int(tf.get_latest_timestamp("arm_r_end_link")),
    )
    positions = {
        str(item["name"]): float(item["position"])
        for item in joints["states"]
    }
    return pose, stamp, positions, ends


class AnchorChangedError(RuntimeError):
    def __init__(self, details):
        self.details = details
        super().__init__(
            f"hold reference changed: {details['translation_mm']:.6f} mm / "
            f"{details['rotation_deg']:.6f} deg; max joint "
            f"{details['max_joint_change_rad']:.8f} rad"
        )


def require_anchor(
    anchor,
    pose,
    positions,
    translation_limit=HOLD_TRANSLATION_M,
):
    d, a = pose_delta(np.asarray(anchor["pose"]), pose)
    differences = {
        j["name"]: float(positions[j["name"]] - j["position"]) for j in anchor["joints"]["states"]
    }
    maximum = max((abs(v) for v in differences.values()), default=0.0)
    if not np.isfinite([d, a, *differences.values()]).all():
        raise RuntimeError("non-finite hold feedback")
    if d <= translation_limit and a <= 0.02 and maximum <= 0.0002:
        return
    raise AnchorChangedError(
        dict(
            original_error="pose or joints changed since preflight",
            reference_pose=anchor["pose"],
            observed_pose=np.asarray(pose).tolist(),
            translation_mm=d * 1000,
            rotation_deg=a,
            joint_changes_rad=differences,
            max_joint_change_rad=maximum,
            limits=dict(
                translation_mm=translation_limit * 1000,
                rotation_deg=0.02,
                joint_change_rad=0.0002,
            ),
        )
    )


def reobserve_anchor(envelope, feedback, phase, *, pending=None, active=False):
    """Discard an unsubmitted prediction; never authorize motion with a shifted anchor."""
    if active:
        raise RuntimeError("cannot reobserve during active motion")
    idle_settling = phase == "SETTLING" and pending is None and not active
    unsent_planning = phase == "PENDING" and not active
    if (
        not idle_settling
        and not unsent_planning
        and phase
        not in ("VERIFYING_OBSERVATION", "CHECKING_VERIFICATION", "VERIFYING_LOCAL_OBSERVATION")
    ):
        raise RuntimeError("anchor shift outside cancellable verification phase")
    # Reacquisition only: body feedback varies in ~0.00009586 rad encoder steps.
    # Allow four steps while retaining the fixed 1 mm envelope and arm limits.
    # This never relaxes the strict pre-send anchor or the configured settling proof.
    d, a = pose_delta(np.asarray(envelope["pose"]), np.asarray(feedback["pose"]))
    if (
        d > 0.001
        or a > 0.2
        or any(
            abs(feedback["joints"][j["name"]] - j["position"])
            > (
                0.0004
                if j["name"] in ("idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3")
                else 0.0002
            )
            for j in envelope["joints"]["states"]
        )
    ):
        raise RuntimeError("anchor shift exceeds last completed endpoint envelope")
    return dict(
        aid=ROBOT_ID,
        pose=feedback["pose"],
        end_state=feedback["ends"],
        joints=dict(states=[dict(name=n, position=p) for n, p in feedback["joints"].items()]),
    )


def checked_plan(job, cfg, *, verify_static_assets=True):
    root = job.parent
    request = json.loads((job / "request.json").read_text())
    anchor = json.loads((job / "anchor.json").read_text())
    target = json.loads((job / "targets.json").read_text())
    proof = json.loads((job / "ik.json").read_text())
    if verify_static_assets:
        assets = json.loads((root / "assets.json").read_text())
        for name, expected in assets.items():
            actual = immutable_asset_identity(name, include_hash=False)
            # Hashes are retained as audit evidence. Stable filesystem identity
            # prevents a cached planner from accepting a replaced asset.
            if any(
                actual[key] != expected[key]
                for key in ("resolved", "dev", "ino", "size", "mtime_ns", "ctime_ns")
            ):
                raise ValueError("preflight asset changed")
    proof_inputs = [
        ("anchor", job / "anchor.json"),
        ("targets", job / "targets.json"),
    ]
    if verify_static_assets:
        proof_inputs.extend((("urdf", MODEL), ("srdf", SRDF), ("joint_config", CONFIG)))
        solver_assets = [
            Path(name) for name in assets if Path(name).name == "g2_joint_anchored_trajectory.py"
        ]
        if len(solver_assets) != 1:
            raise ValueError("planner solver asset identity is ambiguous")
        proof_inputs.append(("solver", solver_assets[0]))
    for name, path in proof_inputs:
        if proof["hashes"][name] != digest(path):
            raise ValueError("preflight input changed: " + name)
    if target != window(anchor, request, cfg):
        raise ValueError("preflight differs from model prefix")
    n = target["action_count"]
    if (
        proof["status"] != "PASS_OFFLINE_ONLY"
        or proof["violations"]
        or proof["collision_pairs"] != 392
        or proof["joint_path_samples_checked"] != 11 * len(target["trajectory"])
        or tuple(proof["trajectory"]["joint_names"]) != RIGHT_JOINTS
    ):
        raise ValueError("IK/collision proof failed")
    q0 = {j["name"]: j["position"] for j in anchor["joints"]["states"]}
    points = np.asarray(proof["trajectory"]["points"])
    if points.shape != (len(target["trajectory"]), 7):
        raise ValueError("IK sample count differs from Cartesian trajectory")
    timing_cfg = cfg
    workflow_phase = anchor.get("workflow", {}).get("phase")
    dynamics_fraction, near_release = execution_dynamics_fraction(
        workflow_phase,
        target.get("predicted_station_distance_m"),
        target.get("release_reference") is not None,
        cfg,
    )
    if (
        cfg.get("trajectory_timing_mode") == "training_rate_with_physical_limits"
        and near_release
    ):
        timing_cfg = dict(
            cfg,
            native_joint_dynamics_fraction=dynamics_fraction,
        )
    timing = retime(
        points,
        [q0[n] for n in RIGHT_JOINTS],
        yaml.load(CONFIG.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)),
        n,
        timing_cfg,
    )
    timing["execution_phase"] = workflow_phase
    timing["near_release_dynamics"] = near_release
    if cfg.get("coupled_window"):
        if proof.get("coupled_gripper_checked") is not True:
            raise ValueError("missing moving-gripper collision proof")
        held = anchor["end_state"]["right_end_state"]["end_states"][0]["position"]
        if cfg.get("trajectory_timing_mode") == "training_rate_with_physical_limits":
            gripper_timing = retime_gripper(
                held, target["gripper_targets"], timing["duration_s"], cfg
            )
            timing.update(gripper_timing)
            timing["stretched_for_physical_limits"] = (
                timing["duration_s"] > timing["nominal_duration_s"] + 1e-9
            )
        else:
            # Legacy commissioning cap; arm and gripper use the same stretched clock.
            minimum_duration = (
                float(np.max(np.abs(np.diff([held, *target["gripper_targets"]]))))
                * len(points)
                / 0.5
            )
            timing["duration_s"] = max(timing["duration_s"], minimum_duration)
        if timing["duration_s"] > cfg["max_duration_s"]:
            raise ValueError("coupled gripper rate exceeds window duration")
    return request, anchor, target, points, timing


def monitored_validation(validate, tick, timeout_s):
    """Run read-only proof validation without suspending feedback supervision.

    Only the caller reads GDK feedback and renews the watchdog. A stuck validator
    cannot authorize a send, extend the planning budget, or keep a dead monitor alive.
    """
    result = queue.Queue(maxsize=1)

    def work():
        try:
            result.put((True, validate()))
        except BaseException as error:
            result.put((False, error))

    deadline = time.monotonic() + timeout_s
    threading.Thread(target=work, daemon=True).start()
    while True:
        tick()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ValueError("local proof validation deadline exceeded")
        try:
            ok, value = result.get(timeout=min(0.005, remaining))
        except queue.Empty:
            continue
        if not ok:
            raise value
        return value


def planner(source, root, initial, cfg, incoming, outgoing, stop):
    from g2_faststart_planner_client import PlannerClient

    # The task child owns only fresh input/output queues. Static IK and mesh
    # assets live in a separate, single-threaded pure-compute service.
    cached_planner = PlannerClient(source)

    def solve(job, anchor, targets):
        job.mkdir(exist_ok=True)
        save(job / "anchor.json", anchor)
        save(job / "targets.json", targets)
        cached_planner.solve(job, coupled_gripper=bool(cfg.get("coupled_window")))

    try:
        cache_info = cached_planner.info()
        held = initial["end_state"]["right_end_state"]["end_states"][0]["position"]
        solve(root / "warmup", initial, dict(trajectory=[initial["pose"] + [held]] * 8))
        save(root / "assets.json", cache_info["assets"])
        save(root / "planner_ready.json", dict(
            pid=os.getpid(), resident_planner_instance=cache_info["instance_id"],
            static_cache_reused=True, static_preload_s=cache_info["preload_s"]))
        while not stop.is_set():
            try:
                job_name, request, anchor = incoming.get(timeout=0.1)
            except queue.Empty:
                continue
            job = Path(job_name)
            began = time.monotonic()
            try:
                while True:
                    target = window(anchor, request, cfg)
                    save(job / "request.json", request)
                    try:
                        solve(job, anchor, target)
                        break
                    except RuntimeError as error:
                        if (
                            not autonomous_model_workflow(cfg)
                            or not joint_step_prediction_rejection(error)
                            or target["samples_per_action"] * 2 > 256
                        ):
                            raise
                        if (time.monotonic() - began) * 1000 >= planning_limit_ms(cfg):
                            raise ValueError("local planning deadline exceeded") from error
                        # Recompute the same unsent Cartesian path more densely;
                        # the IK solver's 0.08 rad bound is never relaxed.
                        request["robot_interpolation_substeps"] = target["samples_per_action"] * 2
                _, _, _, _, timing = checked_plan(job, cfg)
                proof = json.loads((job / "ik.json").read_text())
                answer = dict(
                    status="PLANNED",
                    timing=timing,
                    planning_ms=(time.monotonic() - began) * 1000,
                    planner_phases_ms={
                        "runtime_load": 1000 * proof["planner_runtime_load_seconds"],
                        "ik": 1000 * proof["ik_seconds"],
                        "collision_model_copy": 1000 * proof["collision_model_seconds"],
                        "collision_proof": 1000 * proof["collision_proof_seconds"],
                        "replay_total": 1000 * proof["planner_total_seconds"],
                    },
                    planner_runtime_cache_hit=proof["planner_runtime_cache_hit"],
                )
            except (Exception, SystemExit) as error:
                answer = dict(status="REJECTED", error=f"{type(error).__name__}: {error}")
            save(job / "planning.json", answer)
            outgoing.put((job_name, answer))
    except (Exception, SystemExit) as error:
        save(root / "planner_failure.json", dict(error=str(error)))


def retryable_planner_warmup_error(value):
    """Only a fresh-snapshot FK mismatch may retry before motion is armed."""
    return isinstance(value, str) and value.startswith(
        "GDK TF and URDF FK disagree before IK: "
    )


def watchdog(root, cfg):
    guard = None
    now = None
    try:
        save(root / "watchdog_ready.json", dict(pid=os.getpid()))
        while not (root / "watchdog_armed").exists():
            if (root / "done").exists():
                save(root / "watchdog_result.json", dict(tripped=False))
                return
            time.sleep(0.005)
        while True:
            if (root / "done").exists():
                save(root / "watchdog_result.json", dict(tripped=False))
                return
            guard = json.loads((root / "guard.json").read_text())
            now = time.monotonic_ns()
            failure = watchdog_failure_reason(guard, now, cfg["max_monitor_gap_ms"])
            if failure:
                raise RuntimeError(failure)
            time.sleep(0.005)
    except Exception as error:
        result = dict(tripped=True, reason=str(error), observed_guard=guard, observed_ns=now)
        if guard is not None and now is not None:
            result["heartbeat_age_ms"] = (now - guard["heartbeat_ns"]) / 1e6
        save(root / "watchdog_result.json", result)


def sender(root, cfg, incoming, stop, dagger_fence):
    import agibot_gdk as g

    clock = PTPClock()
    initialized = False
    job = None
    robot = None
    try:
        if g.gdk_init() != g.GDKRes.kSuccess:
            raise RuntimeError("sender initialization failed")
        initialized = True
        raw_robot, tf = g.Robot(), g.TF()
        from dagger_agi1 import GuardedRobot
        raw_robot = GuardedRobot(raw_robot, dagger_fence)
        robot = None
        stop.wait(0.6)
        save(root / "sender_ready.json", dict(pid=os.getpid()))
        while not stop.is_set():
            try:
                job = Path(incoming.get(timeout=0.1))
            except queue.Empty:
                continue
            if robot is None:
                # Strict health monitoring starts only after START has armed
                # the session and the first executable job is received.
                robot = MonitoredRobot(
                    raw_robot,
                    native_collision_required=cfg.get(
                        "native_collision_detection_enabled", True
                    ),
                )
                wait_task_feedback(robot, tf, clock, cfg)
            # The monitor process has just verified immutable assets and the
            # complete collision proof.  Recheck the per-window files and proof
            # result here without hashing the same static robot assets a third time.
            request, anchor, target, points, timing = checked_plan(
                job, cfg, verify_static_assets=False
            )
            pose, _, joints, _ = wait_task_feedback(robot, tf, clock, cfg)
            require_anchor(anchor, pose, joints, cfg["hold_translation_tolerance_m"])
            # Full planning/proof freshness is owned by the executor before it
            # queues this job. The sender only measures the bounded handoff;
            # reapplying the observation-age boundary here creates a race.
            sender_received_age_ms = (clock.now_ns() - request["observation_ns"]) / 1e6
            atomic_write(job / "sender_prepared", "1")
            while not (job / "go").exists():
                if stop.wait(0.002):
                    return
            if stop.is_set():
                return
            pose, _, joints, _ = wait_task_feedback(robot, tf, clock, cfg)
            require_anchor(anchor, pose, joints, cfg["hold_translation_tolerance_m"])
            guard = json.loads((root / "guard.json").read_text())
            now = time.monotonic_ns()
            if (
                not 0 <= now - guard["heartbeat_ns"]
                <= int(cfg["max_monitor_gap_ms"] * 1e6)
                or not 0 <= now - int((job / "go").read_text())
                <= int(cfg["max_monitor_gap_ms"] * 1e6)
                or guard["sequence"] != request["sequence"]
                or (guard["deadline_ns"] is not None and now > guard["deadline_ns"])
                or not (root / "watchdog_armed").exists()
                or (root / "watchdog_result.json").exists()
            ):
                raise ValueError("motion authorization/watchdog not valid")
            # The owner process validates prediction freshness immediately before
            # publishing ``go``. Reapplying the same hard boundary here a few
            # milliseconds later created a race: a request accepted at 749 ms
            # could be rejected by the sender at 754 ms without any motion. The
            # watchdog below still bounds the go-to-submit handoff.
            age = (clock.now_ns() - request["observation_ns"]) / 1e6
            work_ms = local_work_ms(now, request)
            if work_ms > planning_limit_ms(cfg):
                raise ValueError("request-to-send budget exceeded")
            actions = [
                {"right_arm": {"control_type": "ABS_JOINT", "action_data": p.tolist()}}
                for p in points
            ]
            if cfg.get("coupled_window"):
                actions = coupled_actions(points, target["gripper_targets"])
                save(job / "coupled_gdk_packet.json", dict(actions=actions, timing=timing))
            save(
                job / "submitting.json",
                dict(
                    prediction_age_ms=age,
                    sender_received_age_ms=sender_received_age_ms,
                    request_age_ms=work_ms,
                ),
            )
            if stop.is_set():
                raise RuntimeError("session stopped before submission")
            result = robot.trajectory_tracking_control(
                clock.now_ns(), {}, actions, "base_link", timing["duration_s"]
            )
            save(job / "sender_result.json", dict(result=int(result)))
            job = None
    except Exception as error:
        save(
            (job or root) / "sender_result.json",
            dict(
                error=f"{type(error).__name__}: {error}",
                anchor_violation=getattr(error, "details", None),
            ),
        )
    finally:
        if initialized:
            if robot is not None:
                robot.close_monitor()
            g.gdk_release()
        clock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=9107)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    source = args.source_dir.resolve()
    cfg = profile(json.loads((source / "continuous_profile.json").read_text()))
    stationary = cfg["execution_strategy"] == "stationary_segmented"
    fixed_plan = fixed_return_plan(cfg)
    fixed_index = 0
    workflow = dict(phase="PLACEMENT", release_reference=None)
    if ROBOT_ID not in Path("/data/version/aid_info.yaml").read_text():
        raise SystemExit("wrong robot")
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    save(root / "profile.json", cfg)
    progress = Progress()
    state = dict(
        ready=False,
        sequence=0,
        backend="groot_continuous_hold_v1",
        robot_id=ROBOT_ID,
        execution_enabled=args.execute,
        status="STARTING",
        profile=cfg,
        runtime_variant=RUNTIME_VARIANT,
        controller_preflight_passed=False,
    )
    report = dict(
        status="STARTING",
        task_completed=False,
        motion_calls_attempted=0,
        completed_windows=0,
        planned_windows=0,
        gripper_commands=0,
        receipts=[],
        execution_strategy=cfg["execution_strategy"],
    )
    operator_gate = None
    operator_timeout_s = cfg.get("operator_confirmation_timeout_s", 120)
    if args.execute and cfg.get("operator_placement_confirmation") is True:
        try:
            validate_operator_execution_profile(cfg)
            if (type(operator_timeout_s) not in (int, float)
                    or not 0 < operator_timeout_s <= 600):
                raise ValueError("invalid operator confirmation timeout")
            operator_gate = OperatorPlacementGate(
                os.environ.get("AGI1_TASK_ID"),
                json.loads(os.environ.get("AGI1_CHECKPOINT_IDENTITY_JSON", "null")),
                translation_m=cfg["hold_translation_tolerance_m"],
            )
            state.update(task_id=operator_gate.task_id,
                         checkpoint_identity=operator_gate.identity,
                         executor_epoch=operator_gate.epoch)
            report.update(task_id=operator_gate.task_id,
                          checkpoint_identity=operator_gate.identity,
                          executor_epoch=operator_gate.epoch)
        except (ValueError, TypeError) as error:
            report.update(status="BLOCKED_NO_MOTION", error=str(error))
            save(root / "result.json", report)
            return
    if args.execute:
        try:
            require_live_reference(cfg)
        except ValueError as error:
            report.update(status="BLOCKED_NO_MOTION", error=str(error))
            save(root / "result.json", report)
            return
    lock, requests = threading.Lock(), queue.Queue(maxsize=1)
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    from dagger_agi1 import SharedFence
    dagger_fence = SharedFence(ctx.RLock(), ctx.Event(), stop)
    dagger_monitor = None
    incoming, outgoing, send_queue = (ctx.Queue(maxsize=1) for _ in range(3))
    clock = PTPClock()
    worker = sending = watching = server = stop_channel = None
    controller_preflight = None
    controller_gate = ControllerCheckGate(
        state, lock, requests, lambda: controller_preflight.check(phase="prepare")
    )
    initialized = armed = normal_end = False
    active_deadline = None
    started = time.monotonic()
    # The expensive executor stack may be prewarmed while the traditional
    # workflow is still moving.  The task deadline starts only when START
    # explicitly arms this session at the inference station.
    session_deadline = None
    baseline = left_initial = idle_anchor = envelope_anchor = None
    rejecting = 0
    total_path = 0.0
    completed_return_windows = 0
    placement_motion_started = False
    hold = None
    verification_reply = dict(value=None)
    active_samples = active_job = None
    last_feedback = None
    pending_shift = dict(error=None)
    monitor_timing = dict(last_tick_ns=None, max_gap_ms=0.0, phase="startup")
    result_observed = threading.Event()

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            serve_executor_frames(self.connection, self.rfile, self.wfile, self.dispatch)

        def dispatch(self, request):
            if request.get("op") == "prepare_controller":
                return controller_gate.request(request)
            with lock:
                if request.get("op") == "info":
                    reply = executor_info(state, compact=request.get("compact") is True)
                    if "result" in state:
                        result_observed.set()
                elif request.get("op") == "operator_confirm":
                    if operator_gate is None or not state["status"].startswith("WAITING_OPERATOR_"):
                        raise ValueError("executor is not waiting for operator confirmation")
                    reply = operator_gate.decide(request)
                elif request.get("op") == "arm_session":
                    dagger_monitor.gate.arm(__import__('os').environ.get('AGI1_TASK_ID'))
                    controller_gate.require_for_arm()
                    if state.get("status") != "PREWARMED" or state.get("ready"):
                        raise ValueError("executor is not in PREWARMED standby")
                    requests.put_nowait(dict(op="arm_session"))
                    state["status"] = "ARMING"
                    reply = dict(status="ARMING", acknowledgement="no_motion")
                elif request.get("op") == "start_fixed_return":
                    if fixed_plan is None or not args.execute or not state["ready"]:
                        raise ValueError("fixed return is not ready")
                    if state.get("fixed_return_started"):
                        raise ValueError("fixed return already started; do not resend")
                    state["fixed_return_started"] = True
                    reply = dict(status="FIXED_RETURN_STARTED")
                elif request.get("op") == "finish":
                    if progress.pending is not None or not state["ready"]:
                        raise ValueError("cannot finish an active window")
                    state["ready"] = False
                    requests.put_nowait(dict(op="finish"))
                    reply = dict(status="FINISHING")
                elif request.get("op") == "verify_stationary":
                    permit = state.get("stationary_permit", {})
                    if (
                        not stationary
                        or state["status"] != "VERIFYING_OBSERVATION"
                        or request.get("sequence") != progress.sequence
                        or request.get("stationary_token") != permit.get("token")
                    ):
                        raise ValueError("stationary verification phase/token mismatch")
                    verification_reply["value"] = request["stationary_verification"]
                    state["status"] = "CHECKING_VERIFICATION"
                    reply = dict(status="VERIFIED_PENDING", acknowledgement="not_executed")
                elif request.get("op") == "submit_window":
                    if fixed_plan is not None:
                        raise ValueError("external targets disabled for fixed return")
                    if not state["ready"]:
                        raise ValueError("executor is not ready")
                    if stationary:
                        permit = state.get("stationary_permit")
                        if not permit or request.get("stationary_token") != permit["token"]:
                            raise ValueError("stationary permit no longer valid")
                        # Only this robot process can attach the accepted hold phase.
                        request["stationary_permit"] = dict(permit)
                    # Never accept client-provided accounting exemptions.
                    request.pop("verification_wait_ns", None)
                    request.pop("robot_smooth_stationary_intent", None)
                    request.pop("robot_interpolation_substeps", None)
                    progress.accept(request, clock.domain)
                    pending_shift["error"] = None
                    request["accepted_ns"] = time.monotonic_ns()
                    requests.put_nowait(request)
                    state.update(ready=False, status="PENDING")
                    reply = dict(
                        status="PENDING",
                        sequence=request["sequence"],
                        acknowledgement="accepted_not_executed",
                    )
                else:
                    raise ValueError("unknown operation")
            return reply

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    # multiprocessing.Event uses non-reentrant semaphore locks. A signal can
    # interrupt Event.wait() while it owns one; never acquire it in the handler.
    signal_requested = False

    def on_signal(*_):
        nonlocal signal_requested
        signal_requested = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, on_signal)

    import agibot_gdk as g

    try:
        if g.gdk_init() != g.GDKRes.kSuccess:
            raise RuntimeError("monitor initialization failed")
        initialized = True
        raw_robot, tf = g.Robot(), g.TF()
        robot = raw_robot
        if args.execute:
            from agibot_gdk import dds
            from dagger_agi1 import monitor, GuardedRobot, CheckedFence
            dagger_monitor = monitor(dds, dagger_fence)
            raw_robot = GuardedRobot(raw_robot, CheckedFence(dagger_fence, dagger_monitor.gate))
            robot = raw_robot
        health_required = False
        if args.execute:
            stop_channel = MonitorStopChannel()
            from g2_prepare_xichong_agi1 import ControllerPreflight
            # Share this executor's initialized GDK/Robot, and establish DDS
            # channels while the rest of PREPARE runs. No controller call yet.
            controller_preflight = ControllerPreflight(raw_robot)
        stop.wait(0.6)
        passive_feedback(robot, tf)

        def tick():
            nonlocal last_feedback, idle_anchor, hold
            tick_started = time.monotonic_ns()
            previous_tick = monitor_timing["last_tick_ns"]
            if previous_tick is not None:
                monitor_timing["max_gap_ms"] = max(
                    monitor_timing["max_gap_ms"], (tick_started - previous_tick) / 1e6
                )
            monitor_timing["last_tick_ns"] = tick_started
            if signal_requested:
                stop.set()
            if dagger_monitor is not None:
                dagger_monitor.gate.check()
            if stop.is_set() or (
                session_deadline is not None and time.monotonic() > session_deadline
            ):
                raise RuntimeError("session interrupted or deadline reached")
            if health_required:
                def on_stale(error, attempts, elapsed_s):
                    monitor_timing["stale_feedback_retries"] = (
                        monitor_timing.get("stale_feedback_retries", 0) + 1
                    )
                    monitor_timing["max_stale_feedback_wait_ms"] = max(
                        monitor_timing.get("max_stale_feedback_wait_ms", 0.0),
                        elapsed_s * 1000,
                    )
                    monitor_timing["last_stale_feedback_error"] = str(error)
                    if armed:
                        # A stale sample has already passed controller-health
                        # checks. Keep the independent watchdog informed while
                        # no new action is admitted or submitted.
                        save(
                            root / "guard.json",
                            dict(
                                heartbeat_ns=time.monotonic_ns(),
                                deadline_ns=int((active_deadline or session_deadline) * 1e9)
                                if active_deadline or session_deadline
                                else None,
                                sequence=progress.sequence,
                                phase="waiting_fresh_feedback",
                                state=state["status"],
                                stale_attempt=attempts,
                                stale_wait_ms=elapsed_s * 1000,
                                max_tick_gap_ms=monitor_timing["max_gap_ms"],
                            ),
                        )

                pose, stamp, joints, ends = wait_task_feedback(
                    robot,
                    tf,
                    clock,
                    cfg,
                    on_stale=on_stale,
                )
            else:
                pose, stamp, joints, ends = passive_feedback(robot, tf)
            monitor_timing["feedback_duration_ms"] = (time.monotonic_ns() - tick_started) / 1e6
            last_feedback = dict(pose=pose.tolist(), timestamp_ns=stamp, joints=joints, ends=ends)
            if baseline:
                in_workspace(pose, cfg)
                base_joints = {j["name"]: j["position"] for j in baseline["joints"]["states"]}
                for n, p in base_joints.items():
                    if n not in RIGHT_JOINTS and abs(joints[n] - p) > 0.001:
                        raise RuntimeError("non-right-arm joint moved: " + n)
                for side in ("left", "right"):
                    if side == "right" and cfg.get("coupled_window"):
                        if hold is not None:
                            reference = idle_anchor["end_state"]["right_end_state"]["end_states"][
                                0
                            ]["position"]
                            if (
                                abs(
                                    ends["right_end_state"]["end_states"][0]["position"] - reference
                                )
                                > 0.01
                            ):
                                raise RuntimeError("idle coupled gripper moved")
                        continue
                    held = baseline["end_state"][side + "_end_state"]["end_states"][0]["position"]
                    if abs(ends[side + "_end_state"]["end_states"][0]["position"] - held) > 0.01:
                        raise RuntimeError("gripper moved")
                ld, la = pose_delta(
                    left_initial, pose_array(tf.get_tf_from_base_link("arm_l_end_link"))
                )
                if ld > 0.001 or la > 0.1:
                    raise RuntimeError("left arm moved")
            if hold is not None:
                with lock:
                    try:
                        require_anchor(
                            idle_anchor,
                            pose,
                            joints,
                            cfg["hold_translation_tolerance_m"],
                        )
                    except AnchorChangedError as error:
                        if state["status"] == "PENDING":
                            # An unsent plan must be drained before discarding it. Preserve
                            # every detected shift, even if feedback returns to the old pose.
                            reobserve_anchor(
                                envelope_anchor,
                                last_feedback,
                                "PENDING",
                                active=active_job is not None or active_deadline is not None,
                            )
                            pending_shift["error"] = pending_shift["error"] or error
                        elif state["status"] != "SETTLING":
                            raise
                        else:
                            idle_anchor = reobserve_anchor(
                                envelope_anchor,
                                last_feedback,
                                state["status"],
                                pending=progress.pending,
                                active=active_job is not None or active_deadline is not None,
                            )
                            hold = StationaryHold(
                                cfg["stationary_settle_ms"], cfg["max_monitor_gap_ms"]
                            )
                            state.pop("stationary_permit", None)
                            state["ready"] = False
                            events = report.setdefault("settling_restarts", [])
                            event = dict(sequence=progress.sequence, **error.details)
                            events.append(event)
                            save(root / f"settling_restart_{len(events):04d}.json", event)
                hold.observe(stamp, time.monotonic_ns())
            if armed:
                if not watching.is_alive() or (root / "watchdog_result.json").exists():
                    raise RuntimeError("independent watchdog ended")
                save(
                    root / "guard.json",
                    dict(
                        heartbeat_ns=time.monotonic_ns(),
                        deadline_ns=int((active_deadline or session_deadline) * 1e9)
                        if active_deadline or session_deadline
                        else None,
                        sequence=progress.sequence,
                        phase=monitor_timing["phase"],
                        state=state["status"],
                        tick_duration_ms=(time.monotonic_ns() - tick_started) / 1e6,
                        max_tick_gap_ms=monitor_timing["max_gap_ms"],
                    ),
                )
            return pose, stamp, joints, ends

        def anchor_now():
            pose, _, joints, ends = tick()
            return dict(
                aid=ROBOT_ID,
                pose=pose.tolist(),
                end_state=ends,
                joints=dict(states=[dict(name=n, position=p) for n, p in joints.items()]),
                **({"workflow": dict(workflow)} if cfg.get("coupled_workflow") else {}),
            )

        def wait_operator_confirmation(stage, anchor):
            """Keep feedback/watchdog active; this function never sends motion."""
            nonlocal session_deadline, last_request_time, hold
            began = time.monotonic()
            pose, stamp, joints, ends = tick()
            held_now = ends["right_end_state"]["end_states"][0]["position"]
            require_anchor(anchor, pose, joints, cfg["hold_translation_tolerance_m"])
            with lock:
                pending = operator_gate.begin(stage, pose.tolist(), held_now, int(stamp))
                state.update(
                    ready=False,
                    status="WAITING_OPERATOR_%s_CONFIRMATION" % stage.upper(),
                    operator_confirmation=pending,
                    sequence=progress.sequence,
                )
                state.pop("stationary_permit", None)
            report["operator_confirmation"] = pending
            evidence_path = root / ("operator_%s_%s.json" % (stage, pending["confirmation_id"]))
            save(evidence_path, pending)
            save(root / "progress.json", report)
            # Human decision time is separate from the existing motion budget.
            # The watchdog still receives a finite deadline on every tick.
            if session_deadline is not None:
                session_deadline += operator_timeout_s
            try:
                while time.monotonic() - began < operator_timeout_s:
                    monitor_timing["phase"] = "operator_%s_confirmation" % stage
                    pose, stamp, joints, ends = tick()
                    require_anchor(anchor, pose, joints, cfg["hold_translation_tolerance_m"])
                    held_now = ends["right_end_state"]["end_states"][0]["position"]
                    if abs(held_now - pending["gripper_position"]) > .01:
                        raise RuntimeError("gripper moved during operator confirmation")
                    with lock:
                        if operator_gate.pending is not None and "decision" in operator_gate.pending:
                            evidence = operator_gate.consume(pose.tolist(), held_now, int(stamp))
                            state.pop("operator_confirmation", None)
                            break
                    stop.wait(.02)
                else:
                    raise RuntimeError("operator %s confirmation timed out after %.1f s" % (stage, operator_timeout_s))
                report.setdefault("operator_confirmations", []).append(evidence)
                report.pop("operator_confirmation", None)
                save(evidence_path, evidence)
                # Release approval admits only a new prediction, never the
                # window which triggered the human request.
                with lock:
                    hold = (StationaryHold(cfg["stationary_settle_ms"], cfg["max_monitor_gap_ms"])
                            if stationary else None)
                    state.update(ready=not stationary, status="SETTLING" if stationary else "READY",
                                 sequence=progress.sequence)
                last_request_time = time.monotonic()
                monitor_timing["phase"] = "waiting_fresh_prediction_after_operator_%s" % stage
                save(root / "progress.json", report)
                return evidence
            finally:
                if session_deadline is not None:
                    session_deadline -= max(0., operator_timeout_s - (time.monotonic() - began))

        # This anchor is used only to prewarm the IK/collision cache. It is
        # never accepted as an execution anchor. A TF/joint sample can rarely
        # straddle two controller updates, so retry that one exact mismatch
        # with a newly captured passive sample. No sender exists yet and no
        # motion can be submitted during these bounded retries.
        warm_deadline = time.monotonic() + 30
        planner_ready = False
        for warm_attempt in range(1, 4):
            (root / "planner_failure.json").unlink(missing_ok=True)
            (root / "planner_ready.json").unlink(missing_ok=True)
            warm_anchor = anchor_now()
            worker = ctx.Process(
                target=planner,
                args=(source, root, warm_anchor, cfg, incoming, outgoing, stop),
            )
            worker.start()
            while not (root / "planner_ready.json").exists():
                wait_fresh_feedback(tick)
                if time.monotonic() > warm_deadline:
                    raise RuntimeError("planner prewarm deadline exceeded")
                if not worker.is_alive():
                    worker.join(timeout=0.5)
                    failure_path = root / "planner_failure.json"
                    failure = (
                        json.loads(failure_path.read_text()).get("error", "")
                        if failure_path.exists()
                        else "planner exited without a failure report"
                    )
                    if retryable_planner_warmup_error(failure) and warm_attempt < 3:
                        save(
                            root / f"planner_warmup_retry_{warm_attempt:02d}.json",
                            dict(attempt=warm_attempt, error=failure, no_motion=True),
                        )
                        stop.wait(0.05)
                        break
                    raise RuntimeError("planner prewarm failed: " + failure)
                stop.wait(0.02)
            else:
                planner_ready = True
                break
        if not planner_ready:
            raise RuntimeError("planner prewarm failed after bounded retries")

        if args.execute:
            sending = ctx.Process(target=sender, args=(root, cfg, send_queue, stop, dagger_fence))
            watching = ctx.Process(target=watchdog, args=(root, cfg))
            sending.start()
            watching.start()
            ready_files = ["sender_ready.json", "watchdog_ready.json"]
            while not all((root / n).exists() for n in ready_files):
                # The planner is ready, but the sender remains unarmed. Keep
                # consuming fresh passive feedback while helper processes load.
                wait_fresh_feedback(tick)
                if time.monotonic() > warm_deadline:
                    raise RuntimeError("sender/watchdog prewarm deadline exceeded")
                if not worker.is_alive():
                    raise RuntimeError("planner exited after successful prewarm")
                if not sending.is_alive() or not watching.is_alive():
                    raise RuntimeError("sender/watchdog prewarm failed")
                stop.wait(0.02)
        server = Server(("127.0.0.1", args.port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with lock:
            state.update(ready=False, status="PREWARMED" if args.execute else "INITIALIZING_SHADOW")
        save(root / "prewarmed.json", dict(pid=os.getpid(), no_motion=True))

        # Traditional pick/navigation is allowed while prewarmed.  No
        # baseline, watchdog arm, stationary permit or action submission
        # exists before the explicit arm_session RPC sent after START.
        if wait_for_session_arm(args.execute, requests, tick, stop,
                                controller_preflight=controller_gate):
            # START is the boundary at which transient traditional-control modes
            # become forbidden. Shadow retains the passive reader and never
            # creates a sender, watchdog, stop channel or armed health monitor.
            robot = MonitoredRobot(
                raw_robot,
                native_collision_required=cfg.get("native_collision_detection_enabled", True),
            )
            health_required = True
            wait_task_feedback(robot, tf, clock, cfg)
        baseline = idle_anchor = envelope_anchor = anchor_now()
        in_workspace(np.asarray(baseline["pose"]), cfg)
        if (
            cfg.get("coupled_workflow")
            and abs(baseline["end_state"]["right_end_state"]["end_states"][0]["position"]) > 0.03
        ):
            raise ValueError("fresh coupled workflow must start holding the workpiece")
        if fixed_plan is not None:
            d, a = pose_delta(
                np.asarray(baseline["pose"]), np.asarray(fixed_plan["expected_start"])
            )
            if d > 0.0005 or a > 0.1:
                raise ValueError("fixed return start differs from current pose")
        left_initial = pose_array(tf.get_tf_from_base_link("arm_l_end_link"))
        save(root / "initial.json", baseline)
        session_deadline = (
            None
            if cfg.get("unlimited_stationary_wait")
            else time.monotonic() + cfg["max_session_s"]
        )
        if args.execute:
            save(
                root / "guard.json",
                dict(
                    heartbeat_ns=time.monotonic_ns(),
                    deadline_ns=int(session_deadline * 1e9)
                    if session_deadline is not None
                    else None,
                    sequence=0,
                ),
            )
            atomic_write(root / "watchdog_armed", "1")
            armed = True
        hold = (
            StationaryHold(cfg["stationary_settle_ms"], cfg["max_monitor_gap_ms"])
            if stationary
            else None
        )
        with lock:
            state.update(ready=not stationary, status="SETTLING" if stationary else "READY")
        arrival = StationArrival()
        last_request_time = time.monotonic()
        await_model_release = (
            cfg.get("require_model_release_at_station", False)
            and cfg.get("task_kind") == "right_arm_place_and_hold"
        )
        while (
            progress.completed if autonomous_model_workflow(cfg) else progress.sequence
        ) < cfg["max_cycles"]:
            pose, stamp, joints, ends = tick()
            if state["status"] != "PENDING":
                require_anchor(
                    idle_anchor,
                    pose,
                    joints,
                    cfg["hold_translation_tolerance_m"],
                )
            held = ends["right_end_state"]["end_states"][0]["position"]
            return_cfg = (
                workflow_return_config(workflow, held, cfg) if cfg.get("coupled_workflow") else None
            )
            with lock:
                arrived = arrival.update(
                    pose,
                    held,
                    stamp,
                    return_cfg or cfg,
                    settled=not stationary or (hold is not None and hold.ready),
                    idle=progress.pending is None
                    and active_job is None
                    and active_deadline is None
                    and state["status"] in ("SETTLING", "READY", "VERIFYING_STATION_HOLD"),
                )
                if args.execute and arrival.count and (not await_model_release or return_cfg):
                    # Atomically exclude a client submission while confirming arrival.
                    state.update(ready=False, status="VERIFYING_STATION_HOLD")
            if args.execute and arrived and (not await_model_release or return_cfg):
                report.update(
                    status="PASS_COUPLED_WORKFLOW" if return_cfg else "PASS_STATION_HOLD",
                    task_completed=True,
                    final_pose=pose.tolist(),
                )
                if return_cfg:
                    report.update(
                        workflow=dict(workflow), execution_scope="placement_release_return"
                    )
                normal_end = True
                break
            if args.execute and arrival.count and (not await_model_release or return_cfg):
                # Reserve the arrival check before admitting another motion.
                # A fast client must not move away during the three-frame check.
                stop.wait(0.02)
                continue
            with lock:
                if progress.pending is None and state["status"] == "VERIFYING_STATION_HOLD":
                    state.update(ready=not stationary, status="SETTLING" if stationary else "READY")
                if (
                    stationary
                    and hold is not None
                    and hold.ready
                    and progress.pending is None
                    and state["status"] == "SETTLING"
                ):
                    state.update(
                        ready=True,
                        status="READY",
                        stationary_permit=dict(
                            token=uuid.uuid4().hex,
                            sequence=progress.sequence,
                            not_before_ns=clock.now_ns(),
                            gripper_reference=held,
                        ),
                    )
            if (
                not cfg.get("unlimited_stationary_wait")
                and time.monotonic() - last_request_time > 25
            ):
                raise RuntimeError("client/inference idle timeout")
            if fixed_plan is not None and state.get("fixed_return_started") and state["ready"]:
                points = fixed_plan["waypoints"]
                while fixed_index < len(points) - 1:
                    d, a = pose_delta(pose, np.asarray(points[fixed_index]))
                    if d > 0.00015 or a > 0.02:
                        break
                    fixed_index += 1
                request = dict(
                    op="submit_window",
                    robot_id=ROBOT_ID,
                    clock_domain=clock.domain,
                    sequence=progress.sequence,
                    observation_ns=int(stamp),
                    source_pose=pose.tolist(),
                    targets=[points[fixed_index] + [cfg["gripper_hold_reference"]]] * 16,
                    action_source="robot_local_fixed_return",
                )
                with lock:
                    progress.accept(request, clock.domain)
                    pending_shift["error"] = None
                    request["accepted_ns"] = time.monotonic_ns()
                    requests.put_nowait(request)
                    state.update(ready=False, status="PENDING")
            try:
                request = requests.get_nowait()
            except queue.Empty:
                stop.wait(0.02)
                continue
            last_request_time = time.monotonic()
            if request["op"] == "finish":
                report["status"] = (
                    "STOPPED_NOT_AT_STATION" if args.execute else "PASS_CONTINUOUS_SHADOW"
                )
                if not args.execute and (
                    not report["planned_windows"]
                    or any(r["status"] == "REJECTED_NO_MOTION" for r in report["receipts"])
                ):
                    report["status"] = "SHADOW_INCOMPLETE"
                normal_end = True
                break
            job = root / f"cycle_{progress.sequence:04d}"
            job.mkdir()
            save(job / "request.json", request)
            anchor = anchor_now()
            try:
                ages(clock.now_ns(), request, cfg, require_verification=not stationary)
                stationary_intent = None
                if cfg.get("coupled_workflow"):
                    stationary_intent = model_stationary_intent(
                        anchor,
                        request,
                        cfg,
                        workflow["phase"],
                        endpoint_limit_m=(
                            cfg["startup_smoothing_endpoint_m"]
                            if workflow["phase"] == "PLACEMENT" and not placement_motion_started
                            else None
                        ),
                    )
                    if (
                        workflow["phase"] == "RETURNING"
                        and completed_return_windows >= 1
                        and stationary_intent["stationary"]
                    ):
                        receipt = dict(
                            sequence=progress.sequence,
                            status="COMPLETED_MODEL_STATIONARY_NO_MOTION",
                            model_stationary_intent=stationary_intent,
                            workflow=dict(workflow),
                        )
                        progress.finish(verified=False, skipped=True)
                        report["receipts"].append(receipt)
                        report.update(
                            status="PASS_COUPLED_WORKFLOW_MODEL_STATIONARY",
                            task_completed=True,
                            completion_reason="model_stationary_after_verified_return",
                            final_pose=anchor["pose"],
                            workflow=dict(workflow),
                            completed_return_windows=completed_return_windows,
                            completed_windows=progress.completed,
                        )
                        save(job / "receipt.json", receipt)
                        save(root / "progress.json", report)
                        normal_end = True
                        break
                    if (
                        workflow["phase"] == "PLACEMENT"
                        and not placement_motion_started
                        and stationary_intent["stationary"]
                    ):
                        # Preserve the model endpoint while removing internal
                        # backtracking from its initial near-hold prefix.
                        request["robot_smooth_stationary_intent"] = True
                        save(job / "request.json", request)
                incoming.put_nowait((str(job), request, anchor))
                while True:
                    pose, _, joints, _ = tick()
                    if not worker.is_alive():
                        raise RuntimeError("planner died")
                    try:
                        job_name, planned = outgoing.get_nowait()
                        if job_name != str(job):
                            raise RuntimeError("out-of-order planner result")
                        break
                    except queue.Empty:
                        stop.wait(0.01)
                if pending_shift["error"] is not None:
                    raise pending_shift["error"]
                require_anchor(anchor, pose, joints, cfg["hold_translation_tolerance_m"])
                if planned["status"] != "PLANNED":
                    raise ValueError(planned["error"])
                monitor_timing["phase"] = "proof_validation"
                remaining_s = (
                    planning_limit_ms(cfg) - local_work_ms(time.monotonic_ns(), request)
                ) / 1000
                _, _, target, points, timing = monitored_validation(
                    lambda: checked_plan(job, cfg), tick, remaining_s
                )
                monitor_timing["phase"] = "feedback_loop"
                # Include final validation work in the continuous hold/cadence check.
                tick()
                if pending_shift["error"] is not None:
                    raise pending_shift["error"]
                ages(clock.now_ns(), request, cfg, require_verification=not stationary)
                if local_work_ms(time.monotonic_ns(), request) > planning_limit_ms(cfg):
                    raise ValueError("local planning deadline exceeded")
                if (operator_gate is not None
                        and operator_gate.fully_open_ns is None
                        and any(grip < -.03 for grip in target.get("gripper_targets", []))):
                    held_at_anchor = anchor["end_state"]["right_end_state"]["end_states"][0]["position"]
                    if not operator_gate.release_is_authorized(
                        anchor["pose"], held_at_anchor, request["observation_ns"]
                    ):
                        # Account for the accepted request without executing it.
                        # The human response can never revive this stale plan.
                        with lock:
                            receipt = discard_release_prediction(progress, state, report, workflow)
                        save(job / "receipt.json", receipt)
                        wait_operator_confirmation("release", anchor)
                        continue
                if (operator_gate is not None and workflow["phase"] == "RETURNING"
                        and "placement" not in operator_gate.confirmations):
                    raise RuntimeError("withdrawal requires independent post-release placement confirmation")
                if stationary and cfg.get("robot_local_verification"):
                    waiting_started = time.monotonic_ns()
                    with lock:
                        state["status"] = "VERIFYING_LOCAL_OBSERVATION"
                    token = request.get("source_snapshot_token")
                    if not isinstance(token, str) or not token:
                        raise ValueError("source snapshot token missing")
                    packet, blobs = monitored_validation(
                        lambda: local_observation_request(
                            "127.0.0.1",
                            19103,
                            dict(
                                op="verify_stationary",
                                source_snapshot_token=token,
                                observation_ns=request["observation_ns"],
                                gripper_reference=(
                                    anchor["end_state"]["right_end_state"]["end_states"][0][
                                        "position"
                                    ]
                                    if cfg.get("coupled_workflow")
                                    else cfg.get("gripper_hold_reference", 0.0)
                                ),
                                regions=cfg.get("scene_comparison_regions"),
                                scene_change_policy=cfg.get("scene_change_policy", "block"),
                                head_fraction_limit=cfg.get("head_scene_fraction_limit", 0.01),
                                native_collision_required=cfg.get(
                                    "native_collision_detection_enabled", True
                                ),
                            ),
                            5.0,
                        ),
                        tick,
                        6.0,
                    )
                    if (
                        blobs
                        or packet.get("robot_id") != ROBOT_ID
                        or packet.get("source_snapshot_token") != token
                    ):
                        raise ValueError("local verification identity mismatch")
                    request["verification_wait_ns"] = time.monotonic_ns() - waiting_started
                    request["stationary_verification"] = packet["verification"]
                    request["verification_location"] = "robot_local"
                    save(job / "request.json", request)
                    tick()
                elif stationary:
                    waiting_started = time.monotonic_ns()
                    with lock:
                        verification_reply["value"] = None
                        state["status"] = "VERIFYING_OBSERVATION"
                    while True:
                        tick()
                        ages(clock.now_ns(), request, cfg, require_verification=False)
                        with lock:
                            verified = verification_reply["value"]
                            verification_reply["value"] = None
                        if verified is not None:
                            break
                        stop.wait(0.01)
                    request["verification_wait_ns"] = time.monotonic_ns() - waiting_started
                    request["stationary_verification"] = verified
                    save(job / "request.json", request)
                    tick()
                prediction_age_ms = ages(clock.now_ns(), request, cfg)
                if total_path + target["path_m"] > cfg["max_total_path_m"]:
                    if clean_return_path_limit(
                        workflow, held, completed_return_windows
                    ):
                        report.update(
                            status="PASS_COUPLED_WORKFLOW_RETURN_LIMIT",
                            task_completed=True,
                            completion_reason="released_and_returned_before_clean_path_limit",
                            final_pose=pose.tolist(),
                            workflow=dict(workflow),
                            completed_return_windows=completed_return_windows,
                        )
                        normal_end = True
                        break
                    raise ValueError("session path budget exceeded")
            except (ValueError, AnchorChangedError) as error:
                if (
                    await_model_release
                    and not cfg.get("coupled_window")
                    and "release_intent_before_station" in str(error)
                    and hold is not None
                    and hold.ready
                    and model_release_ready(pose, held, request["targets"][0], cfg)
                ):
                    # A model release was rejected by the arm-only planner. Verify it
                    # locally before handing off; never turn an arbitrary failure into release.
                    packet, blobs = monitored_validation(
                        lambda: local_observation_request(
                            "127.0.0.1",
                            19103,
                            dict(
                                op="verify_stationary",
                                source_snapshot_token=request.get("source_snapshot_token"),
                                observation_ns=request["observation_ns"],
                                gripper_reference=cfg.get("gripper_hold_reference", 0.0),
                                regions=cfg.get("scene_comparison_regions"),
                                scene_change_policy=cfg.get("scene_change_policy", "block"),
                                head_fraction_limit=cfg.get("head_scene_fraction_limit", 0.01),
                                native_collision_required=cfg.get(
                                    "native_collision_detection_enabled", True
                                ),
                            ),
                            5.0,
                        ),
                        tick,
                        6.0,
                    )
                    if (
                        blobs
                        or packet.get("robot_id") != ROBOT_ID
                        or packet.get("source_snapshot_token")
                        != request.get("source_snapshot_token")
                    ):
                        raise RuntimeError("release verification identity mismatch")
                    request["stationary_verification"] = packet["verification"]
                    ages(clock.now_ns(), request, cfg)
                    pose, _, _, ends = tick()
                    if not model_release_ready(
                        pose,
                        ends["right_end_state"]["end_states"][0]["position"],
                        request["targets"][0],
                        cfg,
                    ):
                        raise RuntimeError("release station changed")
                    save(job / "request.json", request)
                    report.update(
                        status="PASS_MODEL_RELEASE_AT_STATION",
                        task_completed=True,
                        final_pose=pose.tolist(),
                        model_release_target=request["targets"][0],
                        release_verification=packet["verification"],
                    )
                    normal_end = True
                    break
                if isinstance(error, AnchorChangedError):
                    # The planner has finished, and nothing has been put on the sender queue.
                    idle_anchor = reobserve_anchor(envelope_anchor, last_feedback, state["status"])
                    save(
                        job / "invalidated_anchor.json",
                        dict(
                            **error.details,
                            feedback=last_feedback,
                            disposition="discard_and_reobserve",
                        ),
                    )
                rejecting += 1
                receipt = dict(
                    sequence=progress.sequence, status="REJECTED_NO_MOTION", error=str(error)
                )
                progress.finish(verified=False, rejected=True)
                report["receipts"].append(receipt)
                save(job / "receipt.json", receipt)
                if cfg.get("coupled_workflow") and "release_intent_before_station" in str(error):
                    report.update(
                        status="BLOCKED_MODEL_RELEASE_REFERENCE",
                        task_completed=False,
                        workflow=dict(workflow),
                        release_match=station_match(anchor["pose"], cfg),
                        error="Model requests opening outside the recorded release reference; no release sent.",
                    )
                    normal_end = True
                    break
                with lock:
                    state.update(last_receipt=receipt, sequence=progress.sequence)
                if stop_after_prediction_rejection(error, rejecting, cfg):
                    raise RuntimeError("cannot continue: " + str(error))
                with lock:
                    hold = (
                        StationaryHold(
                            cfg["stationary_settle_ms"], cfg["max_monitor_gap_ms"]
                        )
                        if stationary
                        else None
                    )
                    state.pop("stationary_permit", None)
                    state.update(ready=not stationary, status="SETTLING" if stationary else "READY")
                continue
            receipt = dict(
                sequence=progress.sequence,
                execution_horizon_actions=target["execution_horizon_actions"],
                requested_horizon_actions=target["requested_horizon_actions"],
                rotation_prefix_reobserve=target["rotation_prefix_reobserve"],
                boundary=target["boundary"],
                predicted_station_distance_m=target["predicted_station_distance_m"],
                model_indices=target["model_indices"],
                partial_model_target=target.get("partial_model_target"),
                fully_reached_model_indices=target.get("fully_reached_model_indices"),
                discarded_indices=target["discarded_indices"],
                timing=timing,
                target_pose=target["trajectory"][-1][:7],
                planning_ms=planned["planning_ms"],
                planner_phases_ms=planned.get("planner_phases_ms"),
                planner_runtime_cache_hit=planned.get("planner_runtime_cache_hit"),
                prediction_age_ms=prediction_age_ms,
            )
            if target.get("model_stationary_smoothing") is not None:
                receipt["model_stationary_smoothing"] = target["model_stationary_smoothing"]
            if stationary:
                receipt["stationary_hold"] = dict(
                    samples=hold.samples,
                    max_monitor_gap_ms=hold.max_gap_ns / 1e6,
                    verification_age_ms=(
                        clock.now_ns() - request["stationary_verification"]["observation_ns"]
                    )
                    / 1e6,
                    original_age_limit_ms=cfg["max_stationary_observation_age_ms"],
                    verification_wait_ms=request["verification_wait_ns"] / 1e6,
                    local_work_ms=local_work_ms(time.monotonic_ns(), request),
                )
            if not args.execute:
                receipt["status"] = "PASS_WINDOW_SHADOW"
                progress.finish(verified=False, shadow=True)
            else:
                send_queue.put_nowait(str(job))
                while not (job / "sender_prepared").exists():
                    pose, _, joints, _ = tick()
                    require_anchor(
                        anchor,
                        pose,
                        joints,
                        cfg["hold_translation_tolerance_m"],
                    )
                    if not sending.is_alive() or (job / "sender_result.json").exists():
                        raise RuntimeError("sender failed before arming window")
                    stop.wait(0.002)
                tick()
                # Motion is allowed only after the held phase has passed all final checks.
                hold = None
                if cfg.get("coupled_window"):
                    report["gripper_commands_attempted"] = (
                        report.get("gripper_commands_attempted", 0) + 1
                    )
                began, stable, previous_stamp = time.monotonic(), 0, 0
                # Start the execution budget only after every potentially
                # blocking pre-submit feedback/proof has completed.  Otherwise
                # that work silently consumes the trajectory and settle time.
                active_deadline = (
                    began + timing["duration_s"] + cfg["max_endpoint_settle_s"]
                )
                path = np.vstack([anchor["pose"][:3], np.asarray(target["trajectory"])[:, :3]])
                joint_path = np.vstack([[joints[n] for n in RIGHT_JOINTS], points])
                samples = []
                active_samples, active_job = samples, job
                settling = EndpointSettler(cfg.get("stationary_settle_ms", 300))
                with lock:
                    state["status"] = "EXECUTING"
                # trajectory_tracking_control may hold the GDK feedback service
                # for the complete trajectory.  Publish EXECUTING before GO so
                # the independent watchdog uses active_deadline, rather than
                # mistaking that expected blocking interval for monitor death.
                save(
                    root / "guard.json",
                    dict(
                        heartbeat_ns=time.monotonic_ns(),
                        deadline_ns=int(active_deadline * 1e9),
                        sequence=progress.sequence,
                        phase="motion_submission",
                        state="EXECUTING",
                        tick_duration_ms=0.0,
                        max_tick_gap_ms=monitor_timing["max_gap_ms"],
                    ),
                )
                atomic_write(job / "go", str(time.monotonic_ns()))
                while True:
                    pose, stamp, joints, ends = tick()
                    if time.monotonic() > active_deadline:
                        raise RuntimeError("window endpoint did not converge")
                    cross = point_to_path(pose[:3], path)
                    joint_point = np.array([joints[n] for n in RIGHT_JOINTS])
                    jcross_l2 = point_to_path(joint_point, joint_path)
                    jcross = point_to_path_max_axis(joint_point, joint_path)
                    _, rotated = pose_delta(np.asarray(anchor["pose"]), pose)
                    check_execution_tracking(cross, jcross, rotated, cfg)
                    d, a = pose_delta(pose, np.asarray(receipt["target_pose"]))
                    grip_error = 0.0
                    grip_tracking = None
                    if cfg.get("coupled_window"):
                        gripper_feedback = ends["right_end_state"]["end_states"][0]
                        grips = [
                            anchor["end_state"]["right_end_state"]["end_states"][0]["position"],
                            *target["gripper_targets"],
                        ]
                        grip_tracking = coupled_gripper_tracking(gripper_feedback, grips, cfg)
                        grip_error = grip_tracking["endpoint_error"]
                        if grip_tracking["envelope_exceeded"]:
                            report["gripper_tracking_deviation_samples"] = (
                                report.get("gripper_tracking_deviation_samples", 0) + 1
                            )
                    samples.append(
                        dict(
                            pose=pose.tolist(),
                            timestamp_ns=stamp,
                            error_m=d,
                            error_deg=a,
                            cross_track_m=cross,
                            joint_cross_track_rad=jcross,
                            joint_cross_track_l2_diagnostic_rad=jcross_l2,
                            cartesian_cross_track_diagnostic_only=bool(
                                cfg.get("full_h16")
                                or cfg.get("tracking_deviation_diagnostic_only", False)
                            ),
                            elapsed_s=time.monotonic() - began,
                            joints=joints,
                            gripper_endpoint_error=grip_error,
                            gripper_tracking=grip_tracking,
                            gripper_feedback=(dict(gripper_feedback) if grip_tracking is not None else None),
                        )
                    )
                    sender_result = (
                        json.loads((job / "sender_result.json").read_text())
                        if (job / "sender_result.json").exists()
                        else {}
                    )
                    if sender_result and sender_result.get("result") != 0:
                        detail = sender_result.get("error", "result unknown")
                        raise RuntimeError(f"GDK sender rejected or result unknown: {detail}")
                    stable = (
                        stable + 1
                        if (
                            stamp > previous_stamp
                            and d <= 0.001
                            and a <= 0.2
                            and grip_error <= 0.03
                            and time.monotonic() - began >= timing["duration_s"] + 0.15
                        )
                        else 0
                    )
                    previous_stamp = stamp
                    settled = settling.observe(
                        pose,
                        joints,
                        stamp,
                        time.monotonic_ns(),
                        eligible=(
                            d <= 0.001
                            and a <= 0.2
                            and grip_error <= 0.03
                            and time.monotonic() - began >= timing["duration_s"] + 0.15
                            and sender_result.get("result") == 0
                        ),
                    )
                    samples[-1]["settling"] = dict(settling.evidence)
                    if stable >= 3 and settled and sender_result.get("result") == 0:
                        break
                    stop.wait(0.02)
                save(job / "samples.json", samples)
                receipt.update(
                    status="COMPLETED",
                    final_pose=pose.tolist(),
                    endpoint_verified=True,
                    endpoint_error_m=d,
                    endpoint_error_deg=a,
                    converged_samples=stable,
                    settling=dict(settling.evidence),
                )
                progress.finish(verified=True)
                if cfg.get("coupled_window"):
                    report["gripper_commands"] += 1
                    report["coupled_samples_completed"] = report.get(
                        "coupled_samples_completed", 0
                    ) + len(target["gripper_targets"])
                if cfg.get("coupled_workflow"):
                    previous_phase = workflow["phase"]
                    workflow = advance_workflow(
                        workflow,
                        target,
                        ends["right_end_state"]["end_states"][0]["position"],
                    )
                    if operator_gate is not None:
                        held_now = ends["right_end_state"]["end_states"][0]["position"]
                        if workflow["phase"] != "PLACEMENT":
                            operator_gate.note_release_executed(held_now)
                        else:
                            operator_gate.note_closed_motion(pose.tolist(), held_now)
                    report["workflow"] = dict(workflow)
                    receipt["workflow"] = dict(workflow)
                    if previous_phase == "RETURNING":
                        completed_return_windows += 1
                        report["completed_return_windows"] = completed_return_windows
                    if workflow["phase"] != previous_phase:
                        arrival = StationArrival()
                    if (
                        previous_phase == "PLACEMENT"
                        and target.get("model_stationary_smoothing") is None
                    ):
                        placement_motion_started = True
                active_deadline = None
                total_path += target["path_m"]
                # Freeze the very feedback sample that passed settling, not a later read.
                idle_anchor = dict(
                    aid=ROBOT_ID,
                    pose=pose.tolist(),
                    end_state=ends,
                    joints=dict(states=[dict(name=n, position=p) for n, p in joints.items()]),
                    **({"workflow": dict(workflow)} if cfg.get("coupled_workflow") else {}),
                )
                save(job / "settled_anchor.json", idle_anchor)
                envelope_anchor = idle_anchor
                active_samples = active_job = None
            rejecting = 0
            report["planned_windows"] += 1
            report["receipts"].append(receipt)
            report["completed_windows"] = progress.completed
            save(job / "receipt.json", receipt)
            save(root / "progress.json", report)
            if (operator_gate is not None and workflow["phase"] == "RETURNING"
                    and "placement" not in operator_gate.confirmations):
                # Full-open feedback was verified in the completed release
                # window. Keep this settled pose until a separate physical
                # placement decision; no withdrawal has been admitted yet.
                wait_operator_confirmation("placement", idle_anchor)
            if cfg.get("coupled_window") and not cfg.get("coupled_workflow"):
                report.update(
                    status="PASS_COUPLED_WINDOW" if args.execute else "PASS_COUPLED_SHADOW",
                    task_completed=False,
                    window_completed=bool(args.execute),
                    gripper_endpoint_error=grip_error if args.execute else None,
                    execution_scope="one_coupled_window_not_full_task",
                )
                normal_end = True
                break
            with lock:
                hold = (
                    StationaryHold(cfg["stationary_settle_ms"], cfg["max_monitor_gap_ms"])
                    if stationary
                    else None
                )
                state.pop("stationary_permit", None)
                state.update(
                    ready=not stationary,
                    status="SETTLING" if stationary else "READY",
                    sequence=progress.sequence,
                    last_receipt=receipt,
                )
            last_request_time = time.monotonic()
        else:
            report["status"] = "MAX_CYCLES_NOT_AT_STATION"
            normal_end = True
        if args.execute and report.get("task_completed") and operator_gate is not None:
            # Cover every mechanical completion exit, including stationary,
            # path-limit, training-return and legacy release handoff branches.
            report["placement_verification"] = operator_gate.completion_proof()
    except (Exception, SystemExit) as error:
        stop.set()
        if sending and sending.is_alive():
            sending.terminate()
            sending.join(timeout=0.5)
        progress.latched = True
        report.update(
            status="FAILED_CONTINUOUS" if armed else "BLOCKED_NO_MOTION",
            task_completed=False,
            error=f"{type(error).__name__}: {error}",
            failure_phase=state["status"],
            failure_sequence=progress.sequence,
            last_feedback=last_feedback,
            anchor_violation=getattr(error, "details", None),
            controller_snapshot=getattr(error, "controller_snapshot", None),
            monitor_timing=dict(monitor_timing),
        )
        motion_started = any(root.glob("cycle_*/submitting.json"))
        collision_failure = controller_reported_collision(error)
        safe_stop_required = bool(armed and collision_failure)
        report.update(
            safe_stop_required=safe_stop_required,
            clean_no_motion_failure=bool(armed and not motion_started and not safe_stop_required),
            non_collision_failure=bool(armed and not collision_failure),
            motion_started=motion_started,
            collision_failure=collision_failure,
        )
        if armed and not safe_stop_required:
            # Planning, timing, communication and ordinary execution failures
            # end inference without changing the controller to soft-stop mode.
            # Native collision protection remains responsible for collision stop.
            normal_end = True
        if safe_stop_required and stop_channel:
            try:
                report["monitor_safe_stop"] = stop_channel.safe_stop()
            except Exception as stop_error:
                report["monitor_safe_stop"] = dict(verified=False, error=str(stop_error))
        if active_samples is not None:
            save(active_job / "samples.json", active_samples)
        if isinstance(error, AnchorChangedError):
            save(
                root / "anchor_violation.json",
                dict(
                    phase=state["status"],
                    sequence=progress.sequence,
                    feedback=last_feedback,
                    **error.details,
                ),
            )
    finally:
        with lock:
            state.update(ready=False, status="FINISHING")
        if normal_end or not armed:
            atomic_write(root / "done", "1")
        stop.set()
        for process in (sending, worker):
            if process:
                process.join(timeout=0.5)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1)
        if watching:
            watching.join(timeout=4)
            if watching.is_alive():
                watching.terminate()
                watching.join(timeout=1)
                report["watchdog_cleanup_forced"] = True
        if args.execute and normal_end and report.get("task_completed"):
            wd = root / "watchdog_result.json"
            if not wd.exists() or json.loads(wd.read_text()).get("tripped") is not False:
                report.update(
                    status="FAILED_CONTINUOUS",
                    task_completed=False,
                    error="watchdog did not exit cleanly",
                )
        report["motion_calls_attempted"] = len(list(root.glob("cycle_*/submitting.json")))
        if dagger_monitor is not None:
            report['dagger_fenced'] = dagger_fence.takeover.is_set()
            report['dagger_reason'] = dagger_monitor.gate.reason
            report['dagger_events_path'] = str(dagger_monitor.path)
        if initialized:
            try:
                pose, stamp, _, _ = wait_task_feedback(robot, tf, clock, cfg)
                report.update(
                    final_pose=pose.tolist(),
                    final_feedback_timestamp_ns=stamp,
                    station_match=station_match(pose, cfg),
                )
            except Exception as error:
                report["final_feedback_error"] = str(error)
                if report["task_completed"]:
                    report.update(status="FAILED_CONTINUOUS", task_completed=False)
            if hasattr(robot, "close_monitor"):
                robot.close_monitor()
            if controller_preflight is not None:
                controller_preflight.close()
            g.gdk_release()
        clock.close()
        save(root / "result.json", report)
        with lock:
            state.update(status=report["status"], result=report)
        if server:
            # Keep the result endpoint alive only until the policy client has
            # actually read the terminal result.  The former unconditional
            # two-second sleep delayed MQTT DONE on every successful cycle.
            result_observed.wait(timeout=0.5)
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
