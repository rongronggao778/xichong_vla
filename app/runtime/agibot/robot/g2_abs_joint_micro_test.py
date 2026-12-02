#!/usr/bin/env python3
"""One externally solved right-arm micro trajectory, with isolated GDK sender."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np
import yaml


try:
    from g2_abs_joint_packet import RIGHT_JOINTS, checked_actions
    from g2_groot_breakpoint_micro_test import atomic_write, pose_array, pose_delta
    from g2_ptp_clock import PTPClock
except ModuleNotFoundError:
    from agibot.robot.g2_groot_breakpoint_micro_test import atomic_write, pose_array, pose_delta
    from agibot.robot.g2_ptp_clock import PTPClock
    from agibot.tools.g2_abs_joint_packet import RIGHT_JOINTS, checked_actions


ROBOT_ID = "G2A0104C300331"
MODEL = Path("/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf")
SRDF = Path("/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/G2_t2_crsB_omnipicker.srdf")
CONFIG = Path("/home/agi/app/bin/motion-control/configuration/robot/G2_t2_crsB/model/right_arm.yaml")


class StaleFeedbackError(RuntimeError):
    pass


def wait_fresh_feedback(reader, timeout_s=2.0, poll_interval_s=0.02, on_stale=None):
    """Wait for a sample that still satisfies the unchanged 100 ms freshness limit."""
    if timeout_s <= 0 or poll_interval_s <= 0:
        raise ValueError("feedback wait and polling intervals must be positive")
    started = time.monotonic()
    deadline = time.monotonic() + timeout_s
    attempts = 0
    while True:
        try:
            return reader()
        except StaleFeedbackError as error:
            attempts += 1
            if on_stale is not None:
                on_stale(error, attempts, time.monotonic() - started)
            if time.monotonic() >= deadline:
                raise
            time.sleep(min(poll_interval_s, max(0.0, deadline - time.monotonic())))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_rates(points, q0, duration, joints):
    dt = duration / len(points)
    velocity = np.diff(np.vstack([q0, points, points[-1]]), axis=0) / dt
    acceleration = np.diff(np.vstack([np.zeros(7), velocity, np.zeros(7)]), axis=0) / dt
    vmax = np.max(np.abs(velocity), axis=0)
    amax = np.max(np.abs(acceleration), axis=0)
    vl = np.array([joints[n]["velocity"] for n in RIGHT_JOINTS])
    al = np.array([joints[n]["acceleration"] for n in RIGHT_JOINTS])
    if not np.isfinite([vmax, amax, vl, al]).all() or np.any(vl <= 0) or np.any(al <= 0):
        raise ValueError("invalid rate limits")
    if np.any(vmax > 0.05 * vl) or np.any(amax > 0.05 * al):
        raise ValueError("discrete rates exceed 5% of configured limits")
    return dict(max_velocity_rad_s=vmax.tolist(), max_acceleration_rad_s2=amax.tolist())


def load_plan(args):
    anchor = json.loads(args.anchor.read_text())
    targets = json.loads(args.targets.read_text())
    proof = json.loads(args.ik_report.read_text())
    if anchor["aid"] != ROBOT_ID or ROBOT_ID not in Path("/data/version/aid_info.yaml").read_text():
        raise ValueError("wrong robot")
    hashes = proof["hashes"]
    for name, path in [
        ("anchor", args.anchor),
        ("targets", args.targets),
        ("urdf", MODEL),
        ("srdf", SRDF),
        ("joint_config", CONFIG),
    ]:
        if hashes[name] != digest(path):
            raise ValueError(f"preflight inputs changed: {name}")
    if (
        proof["status"] != "PASS_OFFLINE_ONLY"
        or proof["violations"]
        or proof["collision_pairs"] != 385
    ):
        raise ValueError("no valid self-collision/IK preflight")
    if proof["joint_path_samples_checked"] < 440:
        raise ValueError("insufficient joint path checks")
    xyzq = np.asarray(targets["trajectory"], dtype=float)
    if xyzq.shape != (40, 8) or not np.isfinite(xyzq).all():
        raise ValueError("invalid target path")
    start = np.array(anchor["pose"])
    for point in xyzq:
        distance, angle = pose_delta(start, point[:7])
        if (
            distance > (0.0032 if args.envelope else 0.003001)
            or angle > (0.3 if args.envelope else 0.0001)
            or abs(point[7]) > 1e-9
        ):
            raise ValueError("only <=3 mm translation with closed fixed gripper is supported")
    delta = xyzq[-1, :3] - start[:3]
    if not args.envelope and not np.allclose(delta, [0.003, 0, 0], atol=1e-8, rtol=0):
        raise ValueError("this test only allows +X 3 mm")
    points = np.asarray(proof["trajectory"]["points"], dtype=float)
    actions = checked_actions(points, proof["trajectory"]["joint_names"])
    duration = float(targets["duration_s"])
    if duration != 0.5:
        raise ValueError("first test duration must be 0.5 seconds")
    positions = {j["name"]: j["position"] for j in anchor["joints"]["states"]}
    q0 = np.array([positions[n] for n in RIGHT_JOINTS])
    config = yaml.safe_load(CONFIG.read_text())
    joints = {j["name"]: j for group in config["joints"] for j in group}
    for i, name in enumerate(RIGHT_JOINTS):
        low, high = joints[name].get("position_ik", joints[name]["position"])
        if np.any(points[:, i] < low) or np.any(points[:, i] > high):
            raise ValueError("active joint limit violation")
    rates = validate_rates(points, q0, duration, joints)
    return anchor, xyzq[:, :7], actions, rates


def read_feedback(
    robot,
    tf,
    clock,
    *,
    gripper_reference=None,
    coupled_gripper=False,
    native_collision_required=True,
):
    status = robot.get_motion_control_status()
    collision = robot.get_collision_detection_config()
    joints = robot.get_joint_states()
    end = robot.get_end_state()
    pose = pose_array(tf.get_tf_from_base_link("arm_r_end_link"))
    tf_ns = int(tf.get_latest_timestamp("arm_r_end_link"))
    now = clock.now_ns()
    if (int(status.mode), int(status.control_mode), int(status.error_code)) != (1, 1, 0):
        error = RuntimeError(
            f"unhealthy state {status.mode}/{status.control_mode}/{status.error_code}: {status.error_msg}"
        )
        # Preserve the already-read failure sample; no extra RPC or controller changes.
        error.controller_snapshot = dict(
            mode=int(status.mode),
            control_mode=int(status.control_mode),
            error_code=int(status.error_code),
            error_msg=str(status.error_msg),
            pose=pose.tolist(),
            tf_timestamp_ns=tf_ns,
            observed_phc_ns=now,
            joints=joints,
            end_state=end,
            collision_enabled=bool(collision.is_enabled),
            collision_sensitivity=int(collision.sensitivity),
        )
        raise error
    if (
        bool(collision.is_enabled) != bool(native_collision_required)
        or int(collision.sensitivity) != 3
    ):
        raise RuntimeError("collision protection changed")
    if (
        not 0 <= (now - tf_ns) / 1e9 <= 0.1
        or not 0 <= (now - int(joints["timestamp"])) / 1e9 <= 0.1
    ):
        raise StaleFeedbackError(
            f"stale joint/TF feedback: joint_age_ms={(now - int(joints['timestamp'])) / 1e6:.3f}, "
            f"TF_age_ms={(now - tf_ns) / 1e6:.3f}"
        )
    if any(j["error_code"] for j in joints["states"]):
        raise RuntimeError("joint error")
    gripper = end["right_end_state"]["end_states"][0]["position"]
    if coupled_gripper:
        if not np.isfinite(gripper) or not -0.805 <= gripper <= 0.02:
            raise RuntimeError("invalid coupled gripper feedback")
    elif gripper_reference is None:
        if gripper < -0.03:
            raise RuntimeError("right gripper is not closed")
    elif (
        not np.isfinite([gripper, gripper_reference]).all()
        or not -0.805 <= gripper_reference <= 0.02
        or abs(gripper - gripper_reference) > 0.01
    ):
        raise RuntimeError("right gripper differs from return reference")
    return pose, tf_ns, {j["name"]: float(j["position"]) for j in joints["states"]}, end


def require_anchor(anchor, pose, positions):
    d, a = pose_delta(np.array(anchor["pose"]), pose)
    if d > 0.0001 or a > 0.02:
        raise RuntimeError("pose changed since preflight")
    for joint in anchor["joints"]["states"]:
        if abs(positions[joint["name"]] - joint["position"]) > 0.0002:
            raise RuntimeError("joint configuration changed since preflight")


def worker(args):
    anchor, targets, actions, rates = load_plan(args)
    clock = PTPClock()
    import agibot_gdk as g

    try:
        if g.gdk_init() != g.GDKRes.kSuccess:
            raise RuntimeError("sender init failed")
        robot, tf = g.Robot(), g.TF()
        time.sleep(0.6)
        pose, _, positions, _ = wait_fresh_feedback(lambda: read_feedback(robot, tf, clock))
        require_anchor(anchor, pose, positions)
        atomic_write(args.state_dir / "sender_ready", "1")
        deadline = time.monotonic() + 5
        while not (args.state_dir / "go").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("sender not armed")
            time.sleep(0.005)
        pose, _, positions, _ = read_feedback(robot, tf, clock)
        require_anchor(anchor, pose, positions)
        if time.monotonic_ns() - int((args.state_dir / "go").read_text()) > 100_000_000:
            raise RuntimeError("submission authorization stale")
        atomic_write(args.state_dir / "submitting", str(time.monotonic_ns()))
        started = time.monotonic()
        result = robot.trajectory_tracking_control(clock.now_ns(), {}, actions, "base_link", 0.5)
        atomic_write(
            args.state_dir / "sender_result.json",
            json.dumps(dict(result=int(result), elapsed_s=time.monotonic() - started)),
        )
    except Exception as error:
        atomic_write(
            args.state_dir / "sender_result.json",
            json.dumps(dict(error=f"{type(error).__name__}: {error}")),
        )
    finally:
        g.gdk_release()
        clock.close()


def point_to_path(point, path):
    a, b = path[:-1], path[1:]
    v = b - a
    t = np.clip(np.sum((point - a) * v, axis=1) / np.maximum(np.sum(v * v, axis=1), 1e-20), 0, 1)
    return float(np.min(np.linalg.norm(point - (a + t[:, None] * v), axis=1)))


def point_to_path_max_axis(point, path):
    """Largest single-axis residual at the nearest point on a polyline.

    Joint tracking limits are specified per joint.  Using the seven-dimensional
    Euclidean norm adds small, acceptable errors from several joints together and
    can stop an otherwise well-tracked trajectory.
    """
    a, b = path[:-1], path[1:]
    v = b - a
    t = np.clip(np.sum((point - a) * v, axis=1) / np.maximum(np.sum(v * v, axis=1), 1e-20), 0, 1)
    residuals = point - (a + t[:, None] * v)
    nearest = int(np.argmin(np.linalg.norm(residuals, axis=1)))
    return float(np.max(np.abs(residuals[nearest])))


def execute(args):
    anchor, targets, actions, rates = load_plan(args)
    report = dict(
        status="FAILED", backend="GDK_ABS_JOINT", rates=rates, samples=[], motion_calls_attempted=0
    )
    if not args.execute:
        print(json.dumps(dict(status="DRY_RUN_VALIDATED", rates=rates, motion_commands_sent=0)))
        return
    clock = PTPClock()
    state = Path("/tmp/g2_abs_joint_" + uuid.uuid4().hex)
    state.mkdir(mode=0o700)
    args.state_dir = state
    script = Path(__file__).resolve()
    stopper_script = script.with_name("g2_groot_breakpoint_micro_test.py")
    stopper = sender = None
    initialized = armed = success = False
    import agibot_gdk as g

    log = (state / "subprocess.log").open("w")
    try:
        stopper = subprocess.Popen(
            [sys.executable, str(stopper_script), "--mode", "watchdog", "--state-dir", str(state)],
            stdout=log,
            stderr=log,
        )
        sender = subprocess.Popen(
            [
                sys.executable,
                str(script),
                "--worker",
                *(["--envelope"] if args.envelope else []),
                "--anchor",
                str(args.anchor),
                "--targets",
                str(args.targets),
                "--ik-report",
                str(args.ik_report),
                "--state-dir",
                str(state),
            ],
            stdout=log,
            stderr=log,
        )
        deadline = time.monotonic() + 8
        while not ((state / "sender_ready").exists() and (state / "watchdog_ready").exists()):
            if (
                time.monotonic() > deadline
                or sender.poll() is not None
                or stopper.poll() is not None
            ):
                detail = (
                    (state / "sender_result.json").read_text()
                    if (state / "sender_result.json").exists()
                    else "no sender result"
                )
                raise RuntimeError(f"sender/watchdog failed to become ready: {detail}")
            time.sleep(0.01)
        if g.gdk_init() != g.GDKRes.kSuccess:
            raise RuntimeError("monitor init failed")
        initialized = True
        robot, tf = g.Robot(), g.TF()
        time.sleep(0.6)
        pose, _, positions, ends = wait_fresh_feedback(lambda: read_feedback(robot, tf, clock))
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
        report["before_pose"] = before.tolist()
        report["target_pose"] = targets[-1].tolist()
        atomic_write(state / "heartbeat", str(time.monotonic_ns()))
        atomic_write(state / "armed", "1")
        armed = True
        atomic_write(state / "go", str(time.monotonic_ns()))
        began = time.monotonic()
        stable = 0
        previous_stamp = 0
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
            sample = dict(
                elapsed_s=time.monotonic() - began,
                pose=pose.tolist(),
                error_m=error_m,
                error_deg=error_deg,
                cross_track_m=cross,
                tf_timestamp_ns=stamp,
            )
            report["samples"].append(sample)
            if (
                moved > 0.006
                or rotated > 0.6
                or cross > 0.001
                or left_d > 0.001
                or left_a > 0.1
                or joint_cross > 0.005
            ):
                raise RuntimeError("Cartesian/left-arm motion guard exceeded")
            for name, position in positions.items():
                if name not in RIGHT_JOINTS and abs(current_joints[name] - position) > 0.001:
                    raise RuntimeError(f"non-right-arm joint changed: {name}")
            for side in ("left", "right"):
                if (
                    abs(
                        current_ends[side + "_end_state"]["end_states"][0]["position"]
                        - ends[side + "_end_state"]["end_states"][0]["position"]
                    )
                    > 0.01
                ):
                    raise RuntimeError("gripper position changed")
            atomic_write(state / "heartbeat", str(time.monotonic_ns()))
            if (state / "sender_result.json").exists():
                report["sender"] = json.loads((state / "sender_result.json").read_text())
                if report["sender"].get("result") != 0:
                    raise RuntimeError(f"GDK submit failed: {report['sender']}")
            if (state / "watchdog_result.json").exists():
                raise RuntimeError("watchdog ended during motion")
            stable = (
                stable + 1
                if stamp > previous_stamp
                and error_m <= 0.001
                and error_deg <= 0.2
                and time.monotonic() - began >= 0.6
                else 0
            )
            previous_stamp = stamp
            if stable >= 3 and report.get("sender", {}).get("result") == 0:
                success = True
                report.update(
                    status="PASS_ABS_JOINT_MICRO",
                    final_pose=pose.tolist(),
                    target_error_m=error_m,
                    target_error_deg=error_deg,
                    converged_samples=stable,
                )
                break
            time.sleep(0.02)
        if not success:
            raise RuntimeError("target failed to converge within deadline")
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        report["motion_calls_attempted"] = int((state / "submitting").exists())
        if success:
            atomic_write(state / "done", "1")
        if sender and sender.poll() is None:
            sender.terminate()
            try:
                sender.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                sender.kill()
        if stopper:
            if not armed:
                stopper.terminate()
            try:
                stopper.wait(timeout=4)
            except subprocess.TimeoutExpired:
                stopper.kill()
        if (state / "watchdog_result.json").exists():
            report["watchdog"] = json.loads((state / "watchdog_result.json").read_text())
        if success and report.get("watchdog", {}).get("tripped") is not False:
            success = False
            report.update(status="FAILED", error="watchdog did not finish cleanly")
        if initialized:
            g.gdk_release()
        clock.close()
        log.close()
        report["state_dir"] = str(state)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=2))
    if not success:
        raise SystemExit(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--ik-report", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--envelope", action="store_true", help="bounded 3.2 mm / 0.3 degree validation"
    )
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--state-dir", type=Path)
    args = parser.parse_args()
    if args.worker:
        if args.state_dir is None:
            parser.error("worker needs state directory")
        worker(args)
    else:
        if args.report is None:
            parser.error("--report required")
        execute(args)


if __name__ == "__main__":
    main()
