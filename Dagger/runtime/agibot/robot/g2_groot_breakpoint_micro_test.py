#!/usr/bin/env python3
"""Execute one tightly bounded G2 Cartesian breakpoint with an external watchdog."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

import numpy as np


try:
    from g2_ptp_clock import PTPClock
except ModuleNotFoundError:
    from agibot.robot.g2_ptp_clock import PTPClock


MAX_TRANSLATION_M = 0.005
MAX_ROTATION_DEG = 0.5
MAX_OBSERVED_TRANSLATION_M = 0.006
MAX_OBSERVED_ROTATION_DEG = 0.6
MAX_TARGET_TRANSLATION_ERROR_M = 0.001
MAX_TARGET_ROTATION_ERROR_DEG = 0.2
WATCHDOG_TIMEOUT_S = 0.1
HARD_DEADLINE_S = 8.0
HEARTBEAT_PERIOD_S = 0.02
TRACKING_TIMEOUT_S = 2.5
TRACKING_SAMPLE_PERIOD_S = 0.05
REQUIRED_CONVERGED_SAMPLES = 3
INPUT_GDK = 54
PLAN_JOINT_SPACE = 0
INTERP_CARTESIAN_SPACE = 3
PLAN_POSE = 0
RIGHT_ARM_GROUP = 3
RIGHT_EE_FRAME = "arm_r_end_link"
BASE_FRAME = "base_link"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("execute", "watchdog", "heartbeat"), default="execute")
    parser.add_argument("--target-json", type=Path)
    parser.add_argument("--state-dir", type=Path)
    parser.add_argument("--parent-pid", type=int)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument("--acceleration-limit", type=float, default=0.05)
    parser.add_argument("--ik-only", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--vertical-lift",
        action="store_true",
        help="allow one orientation-preserving +Z lift of 49-50.5 mm",
    )
    return parser.parse_args()


def atomic_write(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value)
    os.replace(temporary, path)


def pose_array(transform: object) -> np.ndarray:
    return np.asarray(
        [
            transform.translation.x,
            transform.translation.y,
            transform.translation.z,
            transform.rotation.x,
            transform.rotation.y,
            transform.rotation.z,
            transform.rotation.w,
        ],
        dtype=np.float64,
    )


def pose_delta(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    for pose in (a, b):
        if pose.shape != (7,) or not np.isfinite(pose).all() or np.linalg.norm(pose[3:]) < 1e-8:
            raise ValueError("pose must contain finite XYZ and a nonzero XYZW quaternion")
    translation = float(np.linalg.norm(a[:3] - b[:3]))
    dot = abs(float(np.dot(a[3:] / np.linalg.norm(a[3:]), b[3:] / np.linalg.norm(b[3:]))))
    rotation = math.degrees(2.0 * math.acos(float(np.clip(dot, -1.0, 1.0))))
    return translation, rotation


def require_converged(
    position_error: float, rotation_error: float, consecutive_samples: int
) -> None:
    """A controller success code or one good final sample is insufficient."""
    if (
        not math.isfinite(position_error)
        or not math.isfinite(rotation_error)
        or position_error < 0
        or rotation_error < 0
        or position_error > MAX_TARGET_TRANSLATION_ERROR_M
        or rotation_error > MAX_TARGET_ROTATION_ERROR_DEG
        or consecutive_samples < REQUIRED_CONVERGED_SAMPLES
    ):
        raise RuntimeError(
            "breakpoint did not produce three consecutive converged feedback samples"
        )


def watchdog_finished_cleanly(result: dict[str, object]) -> bool:
    return result.get("tripped") is False


def heartbeat_timestamp(state_dir: Path, now_ns: int) -> int | None:
    """During motion, a helper cannot keep a stalled feedback loop alive."""
    if not (state_dir / "monitor_motion").exists():
        return now_ns
    try:
        progress_ns = int((state_dir / "parent_progress").read_text())
    except (OSError, ValueError):
        return None
    if not 0 <= (now_ns - progress_ns) / 1e9 <= WATCHDOG_TIMEOUT_S:
        return None
    return progress_ns


def heartbeat_main(state_dir: Path, parent_pid: int) -> None:
    while True:
        if os.getppid() != parent_pid or (state_dir / "done").exists():
            return
        try:
            os.kill(parent_pid, 0)
        except ProcessLookupError:
            return
        timestamp = heartbeat_timestamp(state_dir, time.monotonic_ns())
        if timestamp is None:
            return
        atomic_write(state_dir / "heartbeat", str(timestamp))
        time.sleep(HEARTBEAT_PERIOD_S)


class SafeStopChannel:
    def __init__(self) -> None:
        import agibot_gdk
        from agibot_gdk import dds
        from genie_msgs_pb.msg.CommonRequest_pb2 import CommonRequest
        from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse

        self.gdk = agibot_gdk
        self.request_type = CommonRequest
        self.response: object | None = None
        if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
            raise RuntimeError("watchdog gdk_init failed")
        self.node = dds.Node("groot_breakpoint_watchdog")
        qos = dds.GDKQoS()
        self.publisher = self.node.create_publisher(
            "/MotionControlService/SafeStop/request", CommonRequest, qos
        )
        self.subscriber = self.node.create_subscriber(
            "/MotionControlService/SafeStop/response", CommonResponse, qos, self._callback
        )
        time.sleep(0.1)

    def _callback(self, response: object, *_args: object) -> None:
        self.response = response

    def safe_stop(self) -> dict[str, object]:
        request = self.request_type()
        request.data = 0
        request.uuid = str(uuid.uuid4())
        self.response = None
        self.publisher.publish(request)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            response = self.response
            if response is not None and response.uuid == request.uuid:
                return {
                    "verified": int(response.result) == 0,
                    "result": int(response.result),
                    "reason": str(response.reason),
                }
            time.sleep(0.01)
        return {"verified": False, "reason": "safe-stop response timeout"}

    def close(self) -> None:
        self.gdk.gdk_release()


class RawMotionPlanChannel:
    """Publish the firmware's protobuf request without the GDK dict wrapper."""

    def __init__(self) -> None:
        from agibot_gdk import dds
        from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse
        from genie_msgs_pb.msg.MotionPlanRequest_pb2 import MotionPlanRequest

        self.request_type = MotionPlanRequest
        self.response: object | None = None
        self.node = dds.Node("groot_raw_motion_plan")
        qos = dds.GDKQoS()
        self.publisher = self.node.create_publisher(
            "/MotionControlService/MotionPlan/request", MotionPlanRequest, qos
        )
        self.subscriber = self.node.create_subscriber(
            "/MotionControlService/MotionPlan/response", CommonResponse, qos, self._callback
        )
        time.sleep(0.15)

    def _callback(self, response: object, *_args: object) -> None:
        self.response = response

    def request(
        self,
        target: np.ndarray,
        *,
        speed: float,
        acceleration_limit: float,
        ik_only: bool,
        monitor: Callable[[], None] | None = None,
    ) -> dict[str, object]:
        request = self.request_type()
        request.uuid = str(uuid.uuid4())
        request.input_type = INPUT_GDK
        request.type = PLAN_JOINT_SPACE if ik_only else INTERP_CARTESIAN_SPACE
        request.time_parametization = 0
        request.time = speed
        request.acc = acceleration_limit
        request.timeout = 5.0
        request.log_level = 2
        request.enable_env_collision = True
        request.enable_self_collision = True
        request.enable_com_check = False
        request.enable_joint_limit = True
        request.ik_only = ik_only

        planning_target = request.targets.add()
        planning_target.group_id = RIGHT_ARM_GROUP
        planning_target.target_type = PLAN_POSE
        planning_target.target_frame = RIGHT_EE_FRAME
        planning_target.base_frame = BASE_FRAME
        planning_target.target_pose.position.x = float(target[0])
        planning_target.target_pose.position.y = float(target[1])
        planning_target.target_pose.position.z = float(target[2])
        planning_target.target_pose.orientation.x = float(target[3])
        planning_target.target_pose.orientation.y = float(target[4])
        planning_target.target_pose.orientation.z = float(target[5])
        planning_target.target_pose.orientation.w = float(target[6])

        self.response = None
        if monitor is not None:
            monitor()
        self.publisher.publish(request)
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            if monitor is not None:
                monitor()
            response = self.response
            if response is not None and response.uuid == request.uuid:
                return {
                    "uuid": request.uuid,
                    "result": int(response.result),
                    "reason": str(response.reason),
                    "request_type": int(request.type),
                    "ik_only": bool(request.ik_only),
                }
            time.sleep(0.01)
        raise TimeoutError("raw MotionPlan response timeout")


class SafeStopRequestChannel:
    """Send a reset request from a process that already initialized the GDK."""

    def __init__(self) -> None:
        from agibot_gdk import dds
        from genie_msgs_pb.msg.CommonRequest_pb2 import CommonRequest
        from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse

        self.request_type = CommonRequest
        self.response: object | None = None
        self.node = dds.Node("groot_safe_stop_reset")
        qos = dds.GDKQoS()
        self.publisher = self.node.create_publisher(
            "/MotionControlService/SafeStop/request", CommonRequest, qos
        )
        self.subscriber = self.node.create_subscriber(
            "/MotionControlService/SafeStop/response", CommonResponse, qos, self._callback
        )
        time.sleep(0.15)

    def _callback(self, response: object, *_args: object) -> None:
        self.response = response

    def reset(self) -> dict[str, object]:
        request = self.request_type()
        request.data = 1
        request.uuid = str(uuid.uuid4())
        self.response = None
        self.publisher.publish(request)
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            response = self.response
            if response is not None and response.uuid == request.uuid:
                return {
                    "result": int(response.result),
                    "reason": str(response.reason),
                }
            time.sleep(0.01)
        raise TimeoutError("safe-stop reset response timeout")


def watchdog_main(state_dir: Path) -> None:
    try:
        channel = SafeStopChannel()
    except Exception as error:
        atomic_write(state_dir / "watchdog_failed", f"{type(error).__name__}: {error}")
        return
    try:
        atomic_write(state_dir / "watchdog_ready", "1")
        while not (state_dir / "armed").exists():
            time.sleep(0.005)
        armed_at = time.monotonic()
        tripped_reason = ""
        while True:
            if (state_dir / "done").exists():
                atomic_write(
                    state_dir / "watchdog_result.json",
                    json.dumps({"tripped": False, "safe_stop_verified": False}),
                )
                return
            if time.monotonic() - armed_at > HARD_DEADLINE_S:
                tripped_reason = "hard deadline exceeded"
                break
            try:
                heartbeat_ns = int((state_dir / "heartbeat").read_text())
                heartbeat_age = time.monotonic() - heartbeat_ns / 1e9
            except (FileNotFoundError, ValueError):
                heartbeat_age = math.inf
            if heartbeat_age > WATCHDOG_TIMEOUT_S:
                tripped_reason = "heartbeat deadline exceeded"
                break
            time.sleep(0.005)
        result = channel.safe_stop()
        atomic_write(
            state_dir / "watchdog_result.json",
            json.dumps({"tripped": True, "trip_reason": tripped_reason, **result}),
        )
    finally:
        channel.close()


def execute_main(args: argparse.Namespace) -> None:
    if args.target_json is None or args.report is None:
        raise ValueError("--target-json and --report are required in execute mode")
    payload = json.loads(args.target_json.read_text())
    target = np.asarray(payload["target"], dtype=np.float64)
    if target.shape != (7,) or not np.isfinite(target).all():
        raise ValueError("target must be seven finite XYZ+XYZW values")
    quaternion_norm = float(np.linalg.norm(target[3:]))
    if not 0.999 <= quaternion_norm <= 1.001:
        raise ValueError("target quaternion must be normalized")
    target[3:] /= quaternion_norm
    translation_limit = 0.0505 if args.vertical_lift else MAX_TRANSLATION_M
    observed_translation_limit = 0.052 if args.vertical_lift else MAX_OBSERVED_TRANSLATION_M
    tracking_timeout_s = 5.0 if args.vertical_lift else TRACKING_TIMEOUT_S
    if not 0.0 < args.speed <= 0.05 or not 0.0 < args.acceleration_limit <= 0.05:
        raise ValueError("speed and acceleration limit must be in (0, 0.05]")
    ptp_clock = PTPClock()

    state_dir = Path(f"/tmp/groot_breakpoint_{uuid.uuid4().hex}")
    state_dir.mkdir(mode=0o700)
    script = Path(__file__).resolve()
    watchdog = subprocess.Popen(
        [sys.executable, str(script), "--mode", "watchdog", "--state-dir", str(state_dir)],
        start_new_session=True,
    )
    ready_deadline = time.monotonic() + 5.0
    while not (state_dir / "watchdog_ready").exists():
        if time.monotonic() > ready_deadline:
            watchdog.terminate()
            raise TimeoutError("watchdog failed to become ready")
        time.sleep(0.01)
    heartbeat = subprocess.Popen(
        [
            sys.executable,
            str(script),
            "--mode",
            "heartbeat",
            "--state-dir",
            str(state_dir),
            "--parent-pid",
            str(os.getpid()),
        ],
        start_new_session=True,
    )
    heartbeat_deadline = time.monotonic() + 1.0
    while not (state_dir / "heartbeat").exists():
        if time.monotonic() > heartbeat_deadline:
            heartbeat.terminate()
            watchdog.terminate()
            raise TimeoutError("heartbeat failed to become ready")
        time.sleep(0.005)
    atomic_write(state_dir / "armed", "1")

    import agibot_gdk

    report: dict[str, object] = {
        "status": "FAILED",
        "target": target.tolist(),
        "trajectory_sha256": payload.get("trajectory_sha256"),
        "limits": {
            "translation_m": translation_limit,
            "rotation_deg": MAX_ROTATION_DEG,
            "observed_translation_m": observed_translation_limit,
            "observed_rotation_deg": MAX_OBSERVED_ROTATION_DEG,
            "target_translation_error_m": MAX_TARGET_TRANSLATION_ERROR_M,
            "target_rotation_error_deg": MAX_TARGET_ROTATION_ERROR_DEG,
            "speed": args.speed,
            "acceleration_limit": args.acceleration_limit,
        },
    }
    success = False
    try:
        if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
            raise RuntimeError("agibot_gdk.gdk_init failed")
        try:
            robot = agibot_gdk.Robot()
            tf = agibot_gdk.TF()
            time.sleep(0.5)
            before = pose_array(tf.get_tf_from_base_link("arm_r_end_link"))
            if args.prepare_only:
                raise RuntimeError("AGI1 does not auto-change collision settings or clear faults; commission separately")
                before_status = robot.get_motion_control_status()
                config = agibot_gdk.CollisionDetectionConfig()
                config.is_enabled = True
                config.sensitivity = 3
                config.checkout_timeout_ms = 5
                collision_result = int(robot.set_collision_detection_config(config))
                time.sleep(0.2)
                verified_config = robot.get_collision_detection_config()
                if (
                    collision_result != 0
                    or not bool(verified_config.is_enabled)
                    or int(verified_config.sensitivity) != 3
                ):
                    raise RuntimeError(
                        "collision protection not verified; refusing clear/mode/reset"
                    )
                if int(before_status.error_code) != 0:
                    clear_result = int(robot.clear_motion_control_error())
                else:
                    clear_result = 0
                time.sleep(0.2)
                if int(before_status.control_mode) != 1:
                    mode_result = int(robot.set_control_mode(1))
                else:
                    mode_result = 0
                time.sleep(0.5)
                after_mode_switch = pose_array(tf.get_tf_from_base_link(RIGHT_EE_FRAME))
                switch_translation, switch_rotation = pose_delta(before, after_mode_switch)
                switched_status = robot.get_motion_control_status()
                report.update(
                    {
                        "before_status": {
                            "mode": int(before_status.mode),
                            "control_mode": int(before_status.control_mode),
                            "error_code": int(before_status.error_code),
                            "error_msg": str(before_status.error_msg),
                        },
                        "collision_enable_result": collision_result,
                        "collision_enabled": bool(verified_config.is_enabled),
                        "collision_sensitivity": int(verified_config.sensitivity),
                        "collision_checkout_timeout_ms": int(verified_config.checkout_timeout_ms),
                        "clear_motion_control_error_result": clear_result,
                        "control_mode_switch_result": mode_result,
                        "control_mode_after_switch": int(switched_status.control_mode),
                        "mode_after_switch": int(switched_status.mode),
                        "error_after_switch": int(switched_status.error_code),
                        "mode_switch_translation_m": switch_translation,
                        "mode_switch_rotation_deg": switch_rotation,
                    }
                )
                if collision_result != 0 or not bool(verified_config.is_enabled):
                    raise RuntimeError("failed to enable collision protection")
                if clear_result != 0 or int(switched_status.error_code) != 0:
                    raise RuntimeError("failed to clear motion-control error")
                if mode_result != 0 or int(switched_status.control_mode) != 1:
                    raise RuntimeError("failed to enter joint-position hold mode")
                if switch_translation > 0.001 or switch_rotation > 0.1:
                    raise RuntimeError("position-mode switch caused excessive pose change")

                if int(switched_status.mode) == 0:
                    reset_result = SafeStopRequestChannel().reset()
                    if int(reset_result["result"]) != 0:
                        raise RuntimeError("safe-stop reset failed")
                else:
                    reset_result = {
                        "result": 0,
                        "reason": "not required: control-mode switch already entered reactive mode",
                    }
                time.sleep(0.8)
                after_reset = pose_array(tf.get_tf_from_base_link(RIGHT_EE_FRAME))
                reset_translation, reset_rotation = pose_delta(before, after_reset)
                final_status = robot.get_motion_control_status()
                report.update(
                    {
                        "safe_stop_reset": reset_result,
                        "mode_after_reset": int(final_status.mode),
                        "control_mode_after_reset": int(final_status.control_mode),
                        "error_after_reset": int(final_status.error_code),
                        "after_reset_pose": after_reset.tolist(),
                        "reset_translation_m": reset_translation,
                        "reset_rotation_deg": reset_rotation,
                    }
                )
                if (
                    int(final_status.mode) != 1
                    or int(final_status.control_mode) != 1
                    or int(final_status.error_code) != 0
                ):
                    raise RuntimeError("motion control is not healthy after reset")
                if reset_translation > 0.001 or reset_rotation > 0.1:
                    raise RuntimeError("safe-stop reset caused excessive pose change")
                success = True
                report["status"] = "PASS_POSITION_MODE_PREPARE"
                return
            requested_translation, requested_rotation = pose_delta(before, target)
            if args.vertical_lift:
                requested_delta = target[:3] - before[:3]
                requested_xy = float(np.linalg.norm(requested_delta[:2]))
                if not 0.049 <= float(requested_delta[2]) <= 0.0505:
                    raise RuntimeError("vertical-lift Z displacement must be 49-50.5 mm")
                if requested_xy > 0.001:
                    raise RuntimeError("vertical-lift XY displacement exceeds 1 mm")
                if requested_rotation > 0.1:
                    raise RuntimeError("vertical-lift must preserve end-effector orientation")
            if requested_translation > translation_limit:
                raise RuntimeError(
                    f"requested translation {requested_translation} exceeds {translation_limit}"
                )
            if requested_rotation > MAX_ROTATION_DEG:
                raise RuntimeError(
                    f"requested rotation {requested_rotation} exceeds {MAX_ROTATION_DEG}"
                )
            status = robot.get_motion_control_status()
            collision = robot.get_collision_detection_config()
            if int(status.error_code) != 0 or int(status.mode) != 1:
                raise RuntimeError("motion control is not healthy in reactive mode")
            if not bool(getattr(collision, "is_enabled", getattr(collision, "is_enable", False))):
                raise RuntimeError("collision protection is disabled")
            end_state = robot.get_end_state()["right_end_state"]["end_states"][0]
            if float(end_state["position"]) < -0.03:
                raise RuntimeError("right gripper is not closed")
            control_mode_before = int(status.control_mode)
            mode_result = int(robot.set_control_mode(1)) if control_mode_before != 1 else 0
            time.sleep(0.5)
            after_mode_switch = pose_array(tf.get_tf_from_base_link("arm_r_end_link"))
            switch_translation, switch_rotation = pose_delta(before, after_mode_switch)
            switched_status = robot.get_motion_control_status()
            report.update(
                {
                    "control_mode_before": control_mode_before,
                    "control_mode_switch_result": mode_result,
                    "control_mode_after": int(switched_status.control_mode),
                    "mode_switch_translation_m": switch_translation,
                    "mode_switch_rotation_deg": switch_rotation,
                }
            )
            if mode_result != 0 or int(switched_status.control_mode) != 1:
                raise RuntimeError("failed to enter joint-position hold mode")
            if switch_translation > 0.001 or switch_rotation > 0.1:
                raise RuntimeError("position-mode switch caused excessive pose change")
            raw_channel = RawMotionPlanChannel()
            inflight_samples: list[dict[str, object]] = []
            report["inflight_samples"] = inflight_samples

            def monitor_motion() -> None:
                observed = pose_array(tf.get_tf_from_base_link(RIGHT_EE_FRAME))
                observed_timestamp = int(tf.get_latest_timestamp(RIGHT_EE_FRAME))
                observed_status = robot.get_motion_control_status()
                translation, rotation = pose_delta(before, observed)
                age_s = (ptp_clock.now_ns() - observed_timestamp) / 1e9
                inflight_samples.append(
                    {
                        "pose": observed.tolist(),
                        "translation_m": translation,
                        "rotation_deg": rotation,
                        "tf_age_s": age_s,
                        "error_code": int(observed_status.error_code),
                    }
                )
                if not 0 <= age_s <= WATCHDOG_TIMEOUT_S:
                    raise RuntimeError("stale TF during motion")
                if int(observed_status.error_code) != 0 or int(observed_status.control_mode) != 1:
                    raise RuntimeError("unhealthy control status during motion")
                if translation > observed_translation_limit or rotation > MAX_OBSERVED_ROTATION_DEG:
                    raise RuntimeError(
                        "motion exceeded hard bounds while awaiting controller response"
                    )
                atomic_write(state_dir / "parent_progress", str(time.monotonic_ns()))

            monitor_motion()
            atomic_write(state_dir / "monitor_motion", "1")
            raw_result = raw_channel.request(
                target,
                speed=args.speed,
                acceleration_limit=args.acceleration_limit,
                ik_only=args.ik_only,
                monitor=monitor_motion,
            )
            # Preserve the planner reply even if feedback monitoring fails later.
            report["raw_motion_plan_response"] = raw_result
            tracking_samples: list[dict[str, object]] = []
            report["tracking_samples"] = tracking_samples
            converged_samples = 0
            previous_tf_timestamp = None
            tracking_started = time.monotonic()
            tracking_deadline = time.monotonic() + (0.2 if args.ik_only else tracking_timeout_s)
            while True:
                monitor_motion()
                after = pose_array(tf.get_tf_from_base_link(RIGHT_EE_FRAME))
                tf_timestamp = int(tf.get_latest_timestamp(RIGHT_EE_FRAME))
                fresh_tf = tf_timestamp > 0 and (
                    previous_tf_timestamp is None or tf_timestamp > previous_tf_timestamp
                )
                previous_tf_timestamp = tf_timestamp
                actual_translation, actual_rotation = pose_delta(before, after)
                target_translation_error, target_rotation_error = pose_delta(after, target)
                sample_status = robot.get_motion_control_status()
                tracking_samples.append(
                    {
                        "elapsed_after_response_s": time.monotonic() - tracking_started,
                        "pose": after.tolist(),
                        "tf_timestamp_ns": tf_timestamp,
                        "fresh_tf": fresh_tf,
                        "actual_translation_m": actual_translation,
                        "actual_rotation_deg": actual_rotation,
                        "target_translation_error_m": target_translation_error,
                        "target_rotation_error_deg": target_rotation_error,
                        "mode": int(sample_status.mode),
                        "control_mode": int(sample_status.control_mode),
                        "error_code": int(sample_status.error_code),
                    }
                )
                if int(sample_status.error_code) != 0:
                    raise RuntimeError("motion control reported an error while tracking")
                if (
                    actual_translation > observed_translation_limit
                    or actual_rotation > MAX_OBSERVED_ROTATION_DEG
                ):
                    raise RuntimeError("observed motion exceeded micro-test hard bound")
                if (
                    target_translation_error <= MAX_TARGET_TRANSLATION_ERROR_M
                    and target_rotation_error <= MAX_TARGET_ROTATION_ERROR_DEG
                    and fresh_tf
                ):
                    converged_samples += 1
                else:
                    converged_samples = 0
                if args.ik_only or converged_samples >= REQUIRED_CONVERGED_SAMPLES:
                    break
                if time.monotonic() >= tracking_deadline:
                    break
                time.sleep(TRACKING_SAMPLE_PERIOD_S)
            report.update(
                {
                    "motion_plan_result": int(raw_result["result"]),
                    "motion_plan_reason": raw_result["reason"],
                    "motion_plan_uuid": raw_result["uuid"],
                    "motion_plan_request_type": raw_result["request_type"],
                    "ik_only": raw_result["ik_only"],
                    "before_pose": before.tolist(),
                    "after_pose": after.tolist(),
                    "requested_translation_m": requested_translation,
                    "requested_rotation_deg": requested_rotation,
                    "actual_translation_m": actual_translation,
                    "actual_rotation_deg": actual_rotation,
                    "target_translation_error_m": target_translation_error,
                    "target_rotation_error_deg": target_rotation_error,
                    "tracking_samples": tracking_samples,
                    "converged_samples": converged_samples,
                }
            )
            if int(raw_result["result"]) != 0:
                raise RuntimeError(
                    f"raw MotionPlan returned {raw_result['result']}: {raw_result['reason']}"
                )
            if args.ik_only:
                if actual_translation > 0.0002 or actual_rotation > 0.05:
                    raise RuntimeError("ik_only request unexpectedly moved the robot")
                success = True
                report["status"] = "PASS_IK_ONLY"
                return
            require_converged(target_translation_error, target_rotation_error, converged_samples)
            success = True
            report["status"] = "PASS_BREAKPOINT_1_RAW"
        finally:
            agibot_gdk.gdk_release()
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        if success:
            atomic_write(state_dir / "done", "1")
        heartbeat.send_signal(signal.SIGTERM)
        try:
            heartbeat.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            heartbeat.kill()
        try:
            watchdog.wait(timeout=4.0 if not success else 1.0)
        except subprocess.TimeoutExpired:
            watchdog.kill()
        watchdog_result_path = state_dir / "watchdog_result.json"
        if watchdog_result_path.exists():
            report["watchdog"] = json.loads(watchdog_result_path.read_text())
        else:
            report["watchdog"] = {"tripped": True, "safe_stop_verified": False}
        if success and not watchdog_finished_cleanly(report["watchdog"]):
            success = False
            report["status"] = "FAILED"
            report["error"] = "watchdog tripped or did not finish cleanly"
        report["state_dir"] = str(state_dir)
        ptp_clock.close()
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not success:
            raise SystemExit(2)


def main() -> None:
    args = parse_args()
    if args.mode == "heartbeat":
        if args.state_dir is None or args.parent_pid is None:
            raise ValueError("heartbeat mode requires --state-dir and --parent-pid")
        heartbeat_main(args.state_dir, args.parent_pid)
    elif args.mode == "watchdog":
        if args.state_dir is None:
            raise ValueError("watchdog mode requires --state-dir")
        watchdog_main(args.state_dir)
    else:
        execute_main(args)


if __name__ == "__main__":
    main()
