#!/usr/bin/env python3
"""One fresh GR00T first action, prewarmed IK/sender and independent SafeStop watchdog."""

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import signal
import socketserver
import threading
import time

from g2_abs_joint_micro_test import (
    CONFIG,
    MODEL,
    RIGHT_JOINTS,
    SRDF,
    digest,
    point_to_path,
    pose_array,
    pose_delta,
    read_feedback,
    require_anchor,
    validate_rates,
    wait_fresh_feedback,
)
from g2_groot_breakpoint_micro_test import SafeStopChannel, atomic_write, watchdog_main
from g2_ptp_clock import PTPClock
from g2_single_step_contract import LIMITS, first_action_path, require_age, validate_request, require_initial_reference
import numpy as np
import yaml


ROBOT_ID = "G2A0104C300331"


class MonitorStopChannel(SafeStopChannel):
    """Independent request endpoint using the monitor's already initialized GDK."""

    def __init__(self):
        from agibot_gdk import dds
        from genie_msgs_pb.msg.CommonRequest_pb2 import CommonRequest
        from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse

        self.request_type = CommonRequest
        self.response = None
        self.node = dds.Node("groot_single_step_monitor_stop")
        qos = dds.GDKQoS()
        self.publisher = self.node.create_publisher(
            "/MotionControlService/SafeStop/request", CommonRequest, qos
        )
        self.subscriber = self.node.create_subscriber(
            "/MotionControlService/SafeStop/response", CommonResponse, qos, self._callback
        )


def save(path, value):
    atomic_write(path, json.dumps(value, allow_nan=False))


def checked_plan(root):
    request = json.loads((root / "request.json").read_text())
    anchor = json.loads((root / "anchor.json").read_text())
    targets = json.loads((root / "targets.json").read_text())
    proof = json.loads((root / "ik.json").read_text())
    for name, expected in json.loads((root / "asset_manifest.json").read_text()).items():
        asset = Path(name).stat()
        if asset.st_size != expected["size"] or asset.st_mtime_ns != expected["mtime_ns"]:
            raise ValueError("geometry/config/source asset changed after preflight")
    if anchor["aid"] != ROBOT_ID:
        raise ValueError("wrong anchor identity")
    for key, path in [
        ("anchor", root / "anchor.json"),
        ("targets", root / "targets.json"),
        ("urdf", MODEL),
        ("srdf", SRDF),
        ("joint_config", CONFIG),
    ]:
        if proof["hashes"][key] != digest(path):
            raise ValueError("preflight input changed: " + key)
    if (
        proof["status"] != "PASS_OFFLINE_ONLY"
        or proof["violations"]
        or proof["collision_pairs"] != 392
        or proof["joint_path_samples_checked"] != 88
    ):
        raise ValueError("IK/collision preflight failed")
    expected = first_action_path(anchor, request)
    if targets != expected:
        raise ValueError("path does not match first unmodified model target")
    points = np.asarray(proof["trajectory"]["points"], float)
    if (
        tuple(proof["trajectory"]["joint_names"]) != RIGHT_JOINTS
        or points.shape != (8, 7)
        or not np.isfinite(points).all()
    ):
        raise ValueError("invalid joint packet")
    positions = {j["name"]: j["position"] for j in anchor["joints"]["states"]}
    config = yaml.load(CONFIG.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    joints = {j["name"]: j for group in config["joints"] for j in group}
    for index, name in enumerate(RIGHT_JOINTS):
        lower, upper = joints[name].get("position_ik", joints[name]["position"])
        if np.any(points[:, index] < lower) or np.any(points[:, index] > upper):
            raise ValueError("configured joint limit exceeded")
    rates = validate_rates(points, np.array([positions[n] for n in RIGHT_JOINTS]), 0.5, joints)
    actions = [
        {"right_arm": {"control_type": "ABS_JOINT", "action_data": p.tolist()}} for p in points
    ]
    return request, anchor, np.asarray(targets["trajectory"])[:, :7], actions, rates


def ik_worker(source, root, initial, incoming, outgoing, stop):
    import replay_g2_joint_ik_offline as replay

    cache = {}

    def solve(anchor, targets, destination):
        destination.mkdir(exist_ok=True)
        save(destination / "anchor.json", anchor)
        save(destination / "targets.json", targets)
        with contextlib.redirect_stdout(io.StringIO()):
            replay.main(
                [
                    "--solver",
                    str(source / "g2_joint_anchored_trajectory.py"),
                    "--anchor",
                    str(destination / "anchor.json"),
                    "--trajectory",
                    str(destination / "targets.json"),
                    "--output",
                    str(destination / "ik.json"),
                    "--urdf",
                    str(MODEL),
                    "--srdf",
                    str(SRDF),
                    "--package-root",
                    "/home/agi/app/share",
                    "--joint-config",
                    str(CONFIG),
                    "--position-tolerance-m",
                    "0.0000001",
                    "--rotation-tolerance-rad",
                    "0.0000002",
                ],
                collision_cache=cache,
            )

    try:
        began = time.monotonic()
        held = initial["end_state"]["right_end_state"]["end_states"][0]["position"]
        solve(
            initial,
            dict(trajectory=[initial["pose"] + [held]] * 8, duration_s=0.5),
            root / "warmup",
        )
        # Freeze actual geometry assets for this finite session, not just URDF text.
        assets = {MODEL, SRDF, CONFIG, source / "g2_joint_anchored_trajectory.py", source / "initial_pose_reference.json"}
        limit_file = Path(__file__).with_name("single_step_limits.json")
        if limit_file.exists():
            assets.add(limit_file)
        for _, collision in cache.values():
            assets.update(
                Path(g.meshPath)
                for g in collision.geometryObjects
                if g.meshPath not in ("", "CYLINDER", "BOX", "SPHERE", "CAPSULE", "CONE")
            )
        manifest = {
            str(p): dict(sha256=digest(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
            for p in assets
        }
        save(root / "asset_manifest.json", manifest)
        save(root / "ik_ready.json", dict(warmup_s=time.monotonic() - began))
        while not stop.is_set():
            try:
                request, anchor = incoming.get(timeout=0.1)
                break
            except queue.Empty:
                continue
        else:
            return
        began = time.monotonic()
        clock = PTPClock()
        try:
            require_age(
                clock.now_ns(),
                request["observation_ns"],
                request["accepted_ns"],
                time.monotonic_ns(),
            )
        finally:
            clock.close()
        for name, expected in manifest.items():
            path = Path(name)
            if (
                path.stat().st_size != expected["size"]
                or path.stat().st_mtime_ns != expected["mtime_ns"]
            ):
                raise ValueError("geometry/config/source asset changed")
        targets = first_action_path(anchor, request)
        solve(anchor, targets, root)
        _, _, _, _, rates = checked_plan(root)
        save(
            root / "planned.json", dict(planning_ms=1000 * (time.monotonic() - began), rates=rates)
        )
        outgoing.put(dict(status="PLANNED"))
    except (Exception, SystemExit) as error:
        save(root / "ik_failure.json", dict(error=f"{type(error).__name__}: {error}"))
        outgoing.put(dict(status="BLOCKED", reason=f"{type(error).__name__}: {error}"))


def sender(root, stop):
    import agibot_gdk as g

    initialized = False
    clock = PTPClock()
    try:
        if g.gdk_init() != g.GDKRes.kSuccess:
            raise RuntimeError("sender init failed")
        initialized = True
        robot, tf = g.Robot(), g.TF()
        stop.wait(0.6)
        wait_fresh_feedback(lambda: read_feedback(robot, tf, clock))
        save(root / "sender_ready.json", dict(pid=os.getpid()))
        while not (root / "planned.json").exists():
            if stop.wait(0.002):
                return
        request, anchor, _, actions, _ = checked_plan(root)
        validate_request(request, clock.domain)
        pose, _, joints, _ = read_feedback(robot, tf, clock)
        require_anchor(anchor, pose, joints)
        require_age(
            clock.now_ns(), request["observation_ns"], request["accepted_ns"], time.monotonic_ns()
        )
        atomic_write(root / "sender_plan_ready", "1")
        while not (root / "go").exists():
            if stop.wait(0.001):
                return
        pose, _, joints, _ = read_feedback(robot, tf, clock)
        require_anchor(anchor, pose, joints)
        for name in ("go", "heartbeat"):
            if not 0 <= time.monotonic_ns() - int((root / name).read_text()) <= 100_000_000:
                raise ValueError("submission/monitor authorization stale")
        if not (root / "armed").exists() or (root / "watchdog_result.json").exists():
            raise ValueError("watchdog not available")
        ages = require_age(
            clock.now_ns(), request["observation_ns"], request["accepted_ns"], time.monotonic_ns()
        )
        save(root / "submitting.json", dict(**ages, monotonic_ns=time.monotonic_ns()))
        began = time.monotonic()
        response = robot.trajectory_tracking_control(clock.now_ns(), {}, actions, "base_link", 0.5)
        save(
            root / "sender_result.json",
            dict(result=int(response), elapsed_s=time.monotonic() - began),
        )
    except Exception as error:
        save(root / "sender_result.json", dict(error=f"{type(error).__name__}: {error}"))
    finally:
        if initialized:
            g.gdk_release()
        clock.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--port", type=int, default=9107)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if ROBOT_ID not in Path("/data/version/aid_info.yaml").read_text():
        raise SystemExit("wrong robot")
    root = args.output.resolve()
    root.mkdir(exist_ok=False)
    state = dict(
        ready=False,
        accepted=False,
        status="STARTING",
        execution_enabled=args.execute,
        robot_id=ROBOT_ID,
        backend="groot_single_step_v1",
        motor_commands_sent=0,
        limits=dict(LIMITS),
    )
    report = dict(
        status="BLOCKED",
        execution_enabled=args.execute,
        motion_calls_attempted=0,
        gripper_commands=0,
        samples=[],
        limits=dict(LIMITS),
    )
    lock, requests = threading.Lock(), queue.Queue(maxsize=1)
    context = mp.get_context("spawn")
    stop = context.Event()
    incoming, outgoing = context.Queue(maxsize=1), context.Queue(maxsize=1)
    clock = PTPClock()
    armed = initialized = success = False
    worker = sending = watchdog = server = monitor_stop = None

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(2)
            try:
                raw = self.rfile.readline(65537)
                if not raw.endswith(b"\n") or len(raw) > 65536:
                    raise ValueError("invalid framing")
                request = json.loads(raw)
                with lock:
                    if request.get("op") == "info":
                        reply = dict(state)
                    elif request.get("op") == "submit_first":
                        if not state["ready"] or state["accepted"]:
                            raise ValueError("session not ready or already consumed; no retry")
                        validate_request(request, clock.domain)
                        request["accepted_ns"] = time.monotonic_ns()
                        requests.put_nowait(request)
                        state.update(accepted=True, ready=False, status="PENDING")
                        reply = dict(status="PENDING", acknowledgement="accepted_once_not_executed")
                    else:
                        raise ValueError("allowed operations: info, submit_first")
            except Exception as error:
                reply = dict(status="ERROR", error=str(error))
            self.wfile.write(json.dumps(reply, allow_nan=False).encode() + b"\n")

    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    def on_signal(_signum, _frame):
        stop.set()

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    import agibot_gdk as g

    try:
        if g.gdk_init() != g.GDKRes.kSuccess:
            raise RuntimeError("monitor init failed")
        initialized = True
        robot, tf = g.Robot(), g.TF()
        if args.execute:
            monitor_stop = MonitorStopChannel()
        stop.wait(0.6)
        pose, _, positions, ends = wait_fresh_feedback(lambda: read_feedback(robot, tf, clock))

        def anchor_now():
            pose, _, positions, ends = read_feedback(robot, tf, clock)
            return dict(
                aid=ROBOT_ID,
                pose=pose.tolist(),
                end_state=ends,
                joints=dict(states=[dict(name=n, position=p) for n, p in positions.items()]),
            )

        initial = anchor_now()
        reference_path = Path(__file__).with_name("initial_pose_reference.json")
        require_initial_reference(initial, json.loads(reference_path.read_text()))
        report["initial_reference_sha256"] = digest(reference_path)
        save(root / "initial.json", initial)
        worker = context.Process(
            target=ik_worker,
            args=(args.source_dir.resolve(), root, initial, incoming, outgoing, stop),
        )
        worker.start()
        if args.execute:
            sending = context.Process(target=sender, args=(root, stop))
            watchdog = context.Process(target=watchdog_main, args=(root,))
            sending.start()
            watchdog.start()
        deadline = time.monotonic() + 30
        while not (root / "ik_ready.json").exists() or (
            args.execute
            and (
                not (root / "sender_ready.json").exists() or not (root / "watchdog_ready").exists()
            )
        ):
            read_feedback(robot, tf, clock)
            if stop.is_set() or time.monotonic() > deadline or not worker.is_alive():
                raise RuntimeError("prewarm failed or interrupted")
            if args.execute and (not sending.is_alive() or not watchdog.is_alive()):
                raise RuntimeError("sender/watchdog failed during prewarm")
            stop.wait(0.02)
        server = Server(("127.0.0.1", args.port), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        state.update(ready=True, status="READY")
        save(root / "ready.json", dict(state, pid=os.getpid()))
        print(json.dumps(dict(event="ready", **state)), flush=True)
        deadline = time.monotonic() + 120
        while True:
            pose, _, positions, ends = read_feedback(robot, tf, clock)
            require_anchor(initial, pose, positions)
            if stop.is_set() or time.monotonic() > deadline:
                raise RuntimeError("one-shot session expired or interrupted")
            try:
                request = requests.get_nowait()
                break
            except queue.Empty:
                stop.wait(0.01)
        report["request"] = request
        save(root / "request.json", request)
        require_age(
            clock.now_ns(), request["observation_ns"], request["accepted_ns"], time.monotonic_ns()
        )
        anchor = anchor_now()
        incoming.put_nowait((request, anchor))
        while True:
            pose, _, positions, ends = read_feedback(robot, tf, clock)
            require_anchor(anchor, pose, positions)
            require_age(
                clock.now_ns(),
                request["observation_ns"],
                request["accepted_ns"],
                time.monotonic_ns(),
            )
            if stop.is_set():
                raise RuntimeError("interrupted while planning")
            try:
                result = outgoing.get_nowait()
                break
            except queue.Empty:
                stop.wait(0.01)
        if result["status"] != "PLANNED":
            raise RuntimeError(result["reason"])
        request, anchor, targets, actions, rates = checked_plan(root)
        report.update(rates=rates, target_pose=targets[-1].tolist(), before_pose=anchor["pose"])
        if not args.execute:
            report["status"] = "PASS_SINGLE_STEP_SHADOW"
        else:
            while not (root / "sender_plan_ready").exists():
                read_feedback(robot, tf, clock)
                require_age(
                    clock.now_ns(),
                    request["observation_ns"],
                    request["accepted_ns"],
                    time.monotonic_ns(),
                )
                if not sending.is_alive() or not watchdog.is_alive() or stop.is_set():
                    raise RuntimeError("sender/watchdog unavailable before submission")
                stop.wait(0.001)
            pose, _, positions, ends = read_feedback(robot, tf, clock)
            require_anchor(anchor, pose, positions)
            before = pose.copy()
            left_before = pose_array(tf.get_tf_from_base_link("arm_l_end_link"))
            path = np.vstack([before[:3], targets[:, :3]])
            joint_path = np.vstack(
                [
                    [positions[n] for n in RIGHT_JOINTS],
                    [a["right_arm"]["action_data"] for a in actions],
                ]
            )
            report["pre_go_ages"] = require_age(
                clock.now_ns(),
                request["observation_ns"],
                request["accepted_ns"],
                time.monotonic_ns(),
            )
            atomic_write(root / "heartbeat", str(time.monotonic_ns()))
            atomic_write(root / "armed", "1")
            armed = True
            atomic_write(root / "go", str(time.monotonic_ns()))
            began, stable, previous_stamp = time.monotonic(), 0, 0
            while time.monotonic() - began < 3.5:
                pose, stamp, current_joints, current_ends = read_feedback(robot, tf, clock)
                moved, rotated = pose_delta(before, pose)
                error_m, error_deg = pose_delta(pose, targets[-1])
                cross = point_to_path(pose[:3], path)
                joint_cross = point_to_path(
                    np.array([current_joints[n] for n in RIGHT_JOINTS]), joint_path
                )
                left_d, left_a = pose_delta(
                    left_before, pose_array(tf.get_tf_from_base_link("arm_l_end_link"))
                )
                report["samples"].append(
                    dict(
                        elapsed_s=time.monotonic() - began,
                        pose=pose.tolist(),
                        error_m=error_m,
                        error_deg=error_deg,
                        cross_track_m=cross,
                        tf_timestamp_ns=stamp,
                    )
                )
                if (
                    moved > 0.006
                    or rotated > 0.6
                    or cross > 0.001
                    or left_d > 0.001
                    or left_a > 0.1
                    or joint_cross > 0.005
                ):
                    raise RuntimeError("Cartesian/left-arm/path guard exceeded")
                for name, position in positions.items():
                    if name not in RIGHT_JOINTS and abs(current_joints[name] - position) > 0.001:
                        raise RuntimeError("non-right-arm joint changed: " + name)
                for side in ("left", "right"):
                    if (
                        abs(
                            current_ends[side + "_end_state"]["end_states"][0]["position"]
                            - ends[side + "_end_state"]["end_states"][0]["position"]
                        )
                        > 0.01
                    ):
                        raise RuntimeError("gripper position changed")
                if (
                    stop.is_set()
                    or not watchdog.is_alive()
                    or (root / "watchdog_result.json").exists()
                ):
                    raise RuntimeError("interrupted or watchdog ended during motion")
                atomic_write(root / "heartbeat", str(time.monotonic_ns()))
                if (root / "sender_result.json").exists():
                    report["sender"] = json.loads((root / "sender_result.json").read_text())
                    if report["sender"].get("result") != 0:
                        raise RuntimeError("sender rejected/failed: " + str(report["sender"]))
                stable = (
                    stable + 1
                    if (
                        stamp > previous_stamp
                        and error_m <= 0.001
                        and error_deg <= 0.2
                        and time.monotonic() - began >= 0.6
                    )
                    else 0
                )
                previous_stamp = stamp
                if stable >= 3 and report.get("sender", {}).get("result") == 0:
                    success = True
                    report.update(
                        status="PASS_MODEL_SINGLE_STEP",
                        final_pose=pose.tolist(),
                        target_error_m=error_m,
                        target_error_deg=error_deg,
                        converged_samples=stable,
                    )
                    break
                stop.wait(0.02)
            if not success:
                raise RuntimeError("target did not converge")
    except (Exception, SystemExit) as error:
        report.update(
            status="FAILED_AFTER_ARM" if armed else "BLOCKED_NO_MOTION",
            error=f"{type(error).__name__}: {error}",
        )
        if armed and monitor_stop is not None:
            try:
                report["monitor_safe_stop"] = monitor_stop.safe_stop()
            except Exception as stop_error:
                report["monitor_safe_stop"] = dict(verified=False, error=str(stop_error))
    finally:
        state.update(ready=False, status="FINISHING")
        if success:
            atomic_write(root / "done", "1")
        stop.set()
        if sending:
            sending.join(timeout=0.2)
            if sending.is_alive():
                sending.terminate()
                sending.join(timeout=1)
        if watchdog:
            if not armed:
                watchdog.terminate()
            watchdog.join(timeout=4)
            if watchdog.is_alive():
                watchdog.terminate()
                watchdog.join(timeout=1)
        if worker:
            worker.join(timeout=1)
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=1)
        report["motion_calls_attempted"] = int((root / "submitting.json").exists())
        if (root / "sender_result.json").exists():
            report["sender"] = json.loads((root / "sender_result.json").read_text())
        if (root / "watchdog_result.json").exists():
            report["watchdog"] = json.loads((root / "watchdog_result.json").read_text())
        if success and report.get("watchdog", {}).get("tripped") is not False:
            report.update(status="FAILED_AFTER_ARM", error="watchdog did not exit cleanly")
        if initialized:
            try:
                report["settled_state"] = anchor_now()
            except Exception as error:
                report["settled_state_error"] = str(error)
            g.gdk_release()
        clock.close()
        save(root / "result.json", report)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in ("request", "samples", "settled_state")
                }
            ),
            flush=True,
        )
        state.update(
            status=report["status"],
            result=report,
            motor_commands_sent=report["motion_calls_attempted"],
        )
        if server:
            time.sleep(2)
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
