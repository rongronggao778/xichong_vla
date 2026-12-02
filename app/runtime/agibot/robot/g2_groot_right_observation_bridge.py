#!/usr/bin/env python3
"""Read-only Agibot G2 observation bridge for the right-arm GR00T policy.

This process exposes only read-only ``info``, ``state``, ``snapshot`` and
``verify_stationary`` operations.  It contains no robot command, controller-mode, motion-plan, or
end-effector command API.  The listener is restricted to loopback so access is
expected through an SSH local-forward tunnel.

Run on the G2 control computer after sourcing ``/home/agi/app/env.sh``.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ipaddress
import json
import math
import os
from pathlib import Path
import signal
import socket
import struct
import threading
import time
from typing import Any
import uuid

import cv2
import numpy as np


try:
    from g2_ptp_clock import PTPClock
except ModuleNotFoundError:
    from agibot.robot.g2_ptp_clock import PTPClock


SCHEMA = "g2_groot_right_observation_v1"
PROTOCOL_VERSION = 3
RIGHT_EE_FRAME = "arm_r_end_link"
SOURCE_POSE_FRAME = "base_link"
TRAINING_POSE_FRAME_LABEL = "base_link_tf"
GRIPPER_TRAINING_OPEN = -0.785
GRIPPER_TRAINING_CLOSED = 0.0
GRIPPER_G2_RAW_CLOSED = 120.0
GRIPPER_FEEDBACK_ENCODINGS = ("raw_0_120", "native_radians")
MAX_REQUEST_BYTES = 4096
DEFAULT_TIMEOUT_MS = 500.0

RIGHT_ARM_JOINT_NAMES = (
    "idx61_arm_r_joint1",
    "idx62_arm_r_joint2",
    "idx63_arm_r_joint3",
    "idx64_arm_r_joint4",
    "idx65_arm_r_joint5",
    "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
)


def _state_camera_anchor_ns(tf_timestamp_ns: int, joint_timestamp_ns: int) -> int:
    """Return the timestamp that minimizes worst-case camera skew to TF and joints."""
    tf_timestamp_ns = int(tf_timestamp_ns)
    joint_timestamp_ns = int(joint_timestamp_ns)
    if tf_timestamp_ns <= 0 or joint_timestamp_ns <= 0:
        raise RuntimeError("TF/joint timestamp is missing")
    return (tf_timestamp_ns + joint_timestamp_ns) // 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind-host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9100)
    parser.add_argument("--camera-timeout-ms", type=float, default=DEFAULT_TIMEOUT_MS)
    parser.add_argument("--gdk-warmup-s", type=float, default=2.0)
    parser.add_argument(
        "--expected-robot-id", help="Reject an unexpected AID before initializing GDK"
    )
    parser.add_argument("--max-camera-skew-ms", type=float, default=100.0)
    parser.add_argument("--max-state-camera-skew-ms", type=float, default=50.0)
    parser.add_argument("--gripper-joint-name", default="right_gripper_joint1")
    parser.add_argument(
        "--gripper-feedback-encoding",
        choices=GRIPPER_FEEDBACK_ENCODINGS,
        default="raw_0_120",
    )
    parser.add_argument(
        "--model-input-jpeg-quality",
        type=int,
        default=0,
        help="0 forwards source JPEGs; 80..100 letterboxes to 640x480 then encodes once",
    )
    parser.add_argument("--include-left-observation", action="store_true")
    return parser.parse_args()


def _require_loopback(host: str) -> None:
    try:
        addresses = {item[4][0] for item in socket.getaddrinfo(host, None)}
    except socket.gaierror as error:
        raise ValueError(f"cannot resolve bind host {host!r}: {error}") from error
    if not addresses or any(not ipaddress.ip_address(address).is_loopback for address in addresses):
        raise ValueError("the read-only bridge must bind to a loopback address")


def _normalize_quaternion_xyzw(values: list[float]) -> list[float]:
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError("right EEF quaternion is invalid")
    norm = math.sqrt(sum(value * value for value in values))
    if norm < 1e-8:
        raise ValueError("right EEF quaternion has zero norm")
    return [float(value / norm) for value in values]


def _gripper_feedback_to_training(position: float, encoding: str) -> float:
    if not math.isfinite(position):
        raise ValueError("right gripper feedback is non-finite")
    if encoding == "raw_0_120":
        fraction = min(max(float(position), 0.0), GRIPPER_G2_RAW_CLOSED) / GRIPPER_G2_RAW_CLOSED
        return float(
            GRIPPER_TRAINING_OPEN + fraction * (GRIPPER_TRAINING_CLOSED - GRIPPER_TRAINING_OPEN)
        )
    if encoding == "native_radians":
        if not GRIPPER_TRAINING_OPEN - 0.02 <= position <= GRIPPER_TRAINING_CLOSED + 0.02:
            raise ValueError("native right gripper feedback is out of range")
        return float(min(GRIPPER_TRAINING_CLOSED, max(GRIPPER_TRAINING_OPEN, position)))
    raise ValueError(f"unknown right gripper feedback encoding: {encoding}")


def _enum_name(value: Any) -> str:
    text = str(value)
    return text.rsplit(".", 1)[-1]


def _image_record(image: Any, name: str) -> tuple[dict[str, Any], bytes]:
    payload = bytes(image.data)
    if not payload:
        raise RuntimeError(f"{name} image payload is empty")
    record = {
        "name": name,
        "width": int(image.width),
        "height": int(image.height),
        "timestamp_ns": int(image.timestamp_ns),
        "encoding": _enum_name(image.encoding),
        "color_format": _enum_name(image.color_format),
        "bit_depth": int(image.bit_depth),
        "payload_bytes": len(payload),
    }
    return record, payload


def _model_input_image_record(
    source_record: dict[str, Any], source_payload: bytes, jpeg_quality: int
) -> tuple[dict[str, Any], bytes]:
    if jpeg_quality == 0:
        return source_record, source_payload
    name = str(source_record["name"])
    bgr = cv2.imdecode(np.frombuffer(source_payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"failed to decode {name} source JPEG")
    source_height, source_width = bgr.shape[:2]
    target_width, target_height = 640, 480
    scale = min(target_width / source_width, target_height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    if (resized_width, resized_height) == (source_width, source_height):
        resized = bgr
    else:
        interpolation = cv2.INTER_AREA if scale <= 1.0 else cv2.INTER_CUBIC
        resized = cv2.resize(bgr, (resized_width, resized_height), interpolation=interpolation)
    canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    x0 = (target_width - resized_width) // 2
    y0 = (target_height - resized_height) // 2
    canvas[y0 : y0 + resized_height, x0 : x0 + resized_width] = resized
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise RuntimeError(f"failed to encode {name} model-input JPEG")
    payload = encoded.tobytes()
    record = {
        **source_record,
        "width": target_width,
        "height": target_height,
        "encoding": "JPEG",
        "color_format": "BGR",
        "bit_depth": 8,
        "payload_bytes": len(payload),
        "server_preprocessing": {
            "source_width": source_width,
            "source_height": source_height,
            "resize_mode": "letterbox",
            "target_width": target_width,
            "target_height": target_height,
            "letterbox_scale": scale,
            "letterbox_width": resized_width,
            "letterbox_height": resized_height,
            "letterbox_x0": x0,
            "letterbox_y0": y0,
            "jpeg_quality": jpeg_quality,
        },
    }
    return record, payload


class G2RightObservationSource:
    def __init__(
        self,
        gdk: Any,
        timeout_ms: float,
        max_camera_skew_ms: float,
        max_state_camera_skew_ms: float,
        model_input_jpeg_quality: int,
        gripper_joint_name: str,
        gripper_feedback_encoding: str,
        include_left_observation: bool = False,
    ):
        self.gdk = gdk
        self.include_left_observation = bool(include_left_observation)
        self.clock = PTPClock()
        self.timeout_ms = float(timeout_ms)
        self.max_camera_skew_ms = float(max_camera_skew_ms)
        self.max_state_camera_skew_ms = float(max_state_camera_skew_ms)
        self.model_input_jpeg_quality = int(model_input_jpeg_quality)
        self.gripper_joint_name = str(gripper_joint_name)
        self.gripper_feedback_encoding = str(gripper_feedback_encoding)
        from g2_collision_config_reader import MonitoredRobot

        profile = json.loads(
            Path(__file__).with_name("continuous_profile.json").read_text()
        )
        self.robot = MonitoredRobot(
            gdk.Robot(),
            native_collision_required=profile.get(
                "native_collision_detection_enabled", True
            ),
        )
        self.camera = gdk.Camera()
        self.tf = gdk.TF()
        self.snapshot_lock = threading.RLock()
        self.snapshot_cache = OrderedDict()
        self.snapshot_count = 0
        self.robot_id = read_robot_id()
        # Only immutable, already captured JPEG bytes cross these two workers.
        # Sensor selection and all safety/synchronization checks stay serialized.
        self.image_executor = ThreadPoolExecutor(max_workers=3 if self.include_left_observation else 2, thread_name_prefix="g2-jpeg")

    def cached_snapshot(self):
        with self.snapshot_lock:
            header, blobs = self.snapshot()
            token = uuid.uuid4().hex
            header["snapshot_token"] = token
            self.snapshot_cache[token] = (header, blobs)
            while len(self.snapshot_cache) > 8:
                self.snapshot_cache.popitem(last=False)
            return header, blobs

    def verify_stationary(self, request):
        from g2_groot_live_observation_client import _snapshot_from_packet
        from g2_stationary_verification import sensor_stamp, stationary_verification
        from g2_continuous_contract import SceneChangedError

        with self.snapshot_lock:
            token = request.get("source_snapshot_token")
            if not isinstance(token, str) or token not in self.snapshot_cache:
                raise ValueError(
                    "source snapshot cache missing; reobserve, never reuse a different image"
                )
            before = _snapshot_from_packet(*self.snapshot_cache[token])
            if sensor_stamp(before.metadata) != request.get("observation_ns"):
                raise ValueError("source snapshot timestamp mismatch")
            after = _snapshot_from_packet(*self.snapshot())
            evidence = {}
            try:
                verification = stationary_verification(
                    before,
                    after,
                    evidence=evidence,
                    gripper_reference=request["gripper_reference"],
                    regions=request.get("regions"),
                    scene_change_policy=request.get("scene_change_policy", "block"),
                    head_fraction_limit=request.get("head_fraction_limit", 0.01),
                    native_collision_required=request.get(
                        "native_collision_required", True
                    ),
                )
            except Exception as error:
                directory = os.environ.get("GROOT_OBSERVATION_EVIDENCE_DIR")
                saved = None
                if directory:
                    try:
                        saved = save_verification_failure(
                            directory, before, after, request, evidence, error
                        )
                    except Exception as saving_error:
                        evidence["saving_error"] = str(saving_error)
                error_type = SceneChangedError if isinstance(error, SceneChangedError) else ValueError
                raise error_type(
                    f"{error}; comparison={json.dumps(evidence, ensure_ascii=False)}; evidence_dir={saved}"
                ) from error
            header = self.info()
            header.update(
                images=[],
                verification=verification,
                source_snapshot_token=token,
                verification_location="robot_local",
            )
            return header

    def info(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "robot_id": self.robot_id,
            "protocol_version": PROTOCOL_VERSION,
            "sensor_clock_domain": self.clock.domain,
            "mode": "right_arm_observation_only",
            "operations": ["info", "state", "snapshot", "verify_stationary"],
            "control_api_exposed": False,
            "live_execution_enabled": False,
            "motor_commands_sent": 0,
            "cameras": (["head_color", "hand_left", "hand_right"] if self.include_left_observation else ["head_color", "hand_right"]),
            "state": (["left_pose", "left_gripper", "right_pose", "right_gripper"] if self.include_left_observation else ["right_eef", "right_gripper"]),
            "action": [],
            "source_pose_frame": SOURCE_POSE_FRAME,
            "training_pose_frame_label": TRAINING_POSE_FRAME_LABEL,
            "right_ee_frame": RIGHT_EE_FRAME,
            "left_ee_frame": "arm_l_end_link" if self.include_left_observation else None,
            "left_gripper_joint_name": "idx31_gripper_l_inner_joint1" if self.include_left_observation else None,
            "quaternion_order": "xyzw",
            "gripper_joint_name": self.gripper_joint_name,
            "gripper_feedback_encoding": self.gripper_feedback_encoding,
            "gripper_training_convention": [-0.785, 0.0],
            "max_camera_skew_ms": self.max_camera_skew_ms,
            "max_state_camera_skew_ms": self.max_state_camera_skew_ms,
            "server_model_input_letterbox": self.model_input_jpeg_quality > 0,
            "model_input_jpeg_quality": self.model_input_jpeg_quality or None,
        }

    def _right_gripper(self) -> dict[str, Any]:
        return self._gripper("right", self.gripper_joint_name)

    def _left_gripper(self) -> dict[str, Any]:
        return self._gripper("left", "idx31_gripper_l_inner_joint1")

    def _gripper(self, side, joint_name) -> dict[str, Any]:
        end_state = self.robot.get_end_state()
        right = end_state.get(f"{side}_end_state", {})
        states = right.get("end_states") or []
        names = right.get("names") or []
        if not states:
            raise RuntimeError("right_end_state.end_states is empty")
        if names != [joint_name] or len(states) != 1:
            raise RuntimeError(
                "unexpected right omnipicker feedback schema: "
                f"side={side}, names={names!r}, expected={[joint_name]!r}"
            )
        item = states[0]
        error_code = int(item.get("err_code", item.get("error_code", -1)))
        if error_code != 0:
            raise RuntimeError(f"right gripper error_code={error_code}")
        raw = float(item["position"])
        return {
            "name": str(names[0]),
            "raw_position": raw,
            "training_position": _gripper_feedback_to_training(raw, self.gripper_feedback_encoding),
            "velocity": float(item.get("velocity", 0.0)),
            "effort": float(item.get("effort", 0.0)),
            "error_code": error_code,
        }

    def _right_joint_health(self) -> dict[str, Any]:
        joint_states = self.robot.get_joint_states()
        by_name = {str(item.get("name", "")): item for item in joint_states.get("states", [])}
        missing = [name for name in RIGHT_ARM_JOINT_NAMES if name not in by_name]
        if missing:
            raise RuntimeError(f"missing right arm joints: {missing}")
        records = []
        for name in RIGHT_ARM_JOINT_NAMES:
            item = by_name[name]
            records.append(
                {
                    "name": name,
                    "position": float(item.get("position", 0.0)),
                    "velocity": float(item.get("velocity", 0.0)),
                    "error_code": int(item.get("error_code", -1)),
                }
            )
        errors = [item for item in records if item["error_code"] != 0]
        if errors:
            raise RuntimeError(f"right arm joint errors: {errors}")
        return {
            "timestamp": int(joint_states.get("timestamp", 0)),
            "joints": records,
        }

    def _right_body_health(self) -> dict[str, Any]:
        status = self.robot.get_whole_body_status()
        return {
            "timestamp": int(status.get("timestamp", 0)),
            "right_arm_error": int(status.get("right_arm_error", -1)),
            "right_arm_control": bool(status.get("right_arm_control", False)),
            "right_arm_estop": bool(status.get("right_arm_estop", False)),
            "right_end_error": int(status.get("right_end_error", -1)),
            "right_end_model": str(status.get("right_end_model", "unknown")),
        }

    def _motion_control_health(self) -> dict[str, Any]:
        status = self.robot.get_motion_control_status()
        return {
            "error_code": int(getattr(status, "error_code", -1)),
            "error_msg": str(getattr(status, "error_msg", "")),
            "mode": int(getattr(status, "mode", -1)),
            "control_mode": int(getattr(status, "control_mode", -1)),
            "collision_pairs_1": [str(item) for item in getattr(status, "collision_pairs_1", [])],
            "collision_pairs_2": [str(item) for item in getattr(status, "collision_pairs_2", [])],
        }

    def _collision_protection(self) -> dict[str, Any]:
        config = self.robot.get_collision_detection_config()
        return {
            "is_enabled": bool(getattr(config, "is_enabled", getattr(config, "is_enable", False))),
            "verification_scope": getattr(config, "verification_scope", "live_query"),
            "sensitivity": int(getattr(config, "sensitivity", -1)),
            "checkout_timeout_ms": int(
                getattr(config, "checkout_timeout_ms", getattr(config, "checkout_time_out_ms", -1))
            ),
        }

    def _right_pose(self) -> tuple[list[float], int]:
        return self._pose(RIGHT_EE_FRAME)

    def _left_pose(self) -> tuple[list[float], int]:
        return self._pose("arm_l_end_link")

    def _pose(self, frame) -> tuple[list[float], int]:
        transform = self.tf.get_tf_from_base_link(frame)
        timestamp_ns = int(self.tf.get_latest_timestamp(frame))
        quaternion = _normalize_quaternion_xyzw(
            [
                float(transform.rotation.x),
                float(transform.rotation.y),
                float(transform.rotation.z),
                float(transform.rotation.w),
            ]
        )
        return (
            [
                float(transform.translation.x),
                float(transform.translation.y),
                float(transform.translation.z),
                *quaternion,
            ],
            timestamp_ns,
        )

    def state(self) -> dict[str, Any]:
        started_monotonic_ns = time.monotonic_ns()
        pose, tf_timestamp_ns = self._right_pose()
        header = self.info()
        header.update(
            {
                "state_started_monotonic_ns": started_monotonic_ns,
                "state_finished_monotonic_ns": time.monotonic_ns(),
                "images": [],
                "right_eef_xyz_quaternion_xyzw": pose,
                "right_eef_tf_timestamp_ns": tf_timestamp_ns,
                "right_gripper": self._right_gripper(),
                "right_joint_health": self._right_joint_health(),
                "right_body_health": self._right_body_health(),
                "motion_control_health": self._motion_control_health(),
                "collision_protection": self._collision_protection(),
            }
        )
        return header

    def snapshot(self, *, enforce_sync: bool = True) -> tuple[dict[str, Any], list[bytes]]:
        started_wall_ns = time.time_ns()
        started_monotonic_ns = time.monotonic_ns()

        # State is the inference action anchor.  Read TF/joints first, then select
        # the buffered head frame nearest to their midpoint.  Reading the latest
        # camera first and state afterwards made a fixed sensor phase offset look
        # like a synchronization failure even when a better camera frame existed.
        pose, tf_timestamp_ns = self._right_pose()
        joint_health = self._right_joint_health()
        state_read_finished_ns = time.monotonic_ns()
        joint_timestamp_ns = int(joint_health["timestamp"])
        state_camera_anchor_ns = _state_camera_anchor_ns(
            tf_timestamp_ns, joint_timestamp_ns
        )
        head = self.camera.get_nearest_image(
            self.gdk.CameraType.kHeadColor,
            state_camera_anchor_ns,
            self.timeout_ms,
        )
        right = self.camera.get_nearest_image(
            self.gdk.CameraType.kHandRightColor,
            int(head.timestamp_ns),
            self.timeout_ms,
        )
        head_record, head_payload = _image_record(head, "head_color")
        right_record, right_payload = _image_record(right, "hand_right")
        records, payloads = [head_record, right_record], [head_payload, right_payload]
        left_state = {}
        if self.include_left_observation:
            left = self.camera.get_nearest_image(
                self.gdk.CameraType.kHandLeftColor, int(head.timestamp_ns), self.timeout_ms
            )
            left_record, left_payload = _image_record(left, "hand_left")
            records.insert(1, left_record)
            payloads.insert(1, left_payload)
            left_pose, left_timestamp = self._left_pose()
            left_state = {
                "left_eef_xyz_quaternion_xyzw": left_pose,
                "left_eef_tf_timestamp_ns": left_timestamp,
                "left_gripper": self._left_gripper(),
            }
        camera_read_finished_ns = time.monotonic_ns()
        camera_skew_ms = (max(r["timestamp_ns"] for r in records) - min(r["timestamp_ns"] for r in records)) / 1e6
        if camera_skew_ms > self.max_camera_skew_ms:
            raise RuntimeError(
                f"camera timestamp skew {camera_skew_ms:.3f} ms exceeds "
                f"{self.max_camera_skew_ms:.3f} ms"
            )

        gripper = self._right_gripper()
        body_health = self._right_body_health()
        motion_control_health = self._motion_control_health()
        collision_protection = self._collision_protection()
        camera_to_tf_skew_ms = abs(tf_timestamp_ns - head_record["timestamp_ns"]) / 1e6
        camera_to_joint_skew_ms = (
            abs(int(joint_health["timestamp"]) - head_record["timestamp_ns"]) / 1e6
        )
        maximum_state_camera_skew_ms = max(camera_to_tf_skew_ms, camera_to_joint_skew_ms)
        if self.include_left_observation:
            maximum_state_camera_skew_ms = max(
                maximum_state_camera_skew_ms,
                abs(left_state["left_eef_tf_timestamp_ns"] - head_record["timestamp_ns"]) / 1e6,
            )
        if enforce_sync and maximum_state_camera_skew_ms > self.max_state_camera_skew_ms:
            raise RuntimeError(
                f"state-camera timestamp skew {maximum_state_camera_skew_ms:.3f} ms "
                f"exceeds {self.max_state_camera_skew_ms:.3f} ms"
            )
        # Validate camera/state synchronization before CPU-side resizing so
        # preprocessing time cannot make an otherwise synchronized sample look
        # stale.  Original timestamps remain attached to the derived images.
        health_read_finished_ns = time.monotonic_ns()
        if self.model_input_jpeg_quality:
            futures = [self.image_executor.submit(
                _model_input_image_record, record, payload, self.model_input_jpeg_quality
            ) for record, payload in zip(records, payloads)]
            prepared = [future.result() for future in futures]
            records = [record for record, payload in prepared]
            payloads = [payload for record, payload in prepared]
        self.snapshot_count += 1
        finished_monotonic_ns = time.monotonic_ns()
        # Sensors use the PHC, which can differ from CLOCK_REALTIME by months.
        # Keep wall timestamps for human diagnostics only.
        capture_finished_ptp_ns = self.clock.now_ns()
        sensor_age_ms = (
            capture_finished_ptp_ns
            - min(
                *[record["timestamp_ns"] for record in records],
                tf_timestamp_ns, int(joint_health["timestamp"]),
                left_state.get("left_eef_tf_timestamp_ns", tf_timestamp_ns),
            )
        ) / 1e6

        header = self.info()
        header.update(
            {
                "snapshot_index": self.snapshot_count,
                "capture_started_wall_ns": started_wall_ns,
                "capture_started_monotonic_ns": started_monotonic_ns,
                "capture_finished_monotonic_ns": finished_monotonic_ns,
                "capture_finished_ptp_ns": capture_finished_ptp_ns,
                "capture_duration_ms": (finished_monotonic_ns - started_monotonic_ns) / 1e6,
                "capture_timing_ms": {
                    "state_read_ms": (state_read_finished_ns - started_monotonic_ns) / 1e6,
                    "camera_read_ms": (camera_read_finished_ns - state_read_finished_ns) / 1e6,
                    "health_and_sync_ms": (health_read_finished_ns - camera_read_finished_ns) / 1e6,
                    "jpeg_preprocess_ms": (finished_monotonic_ns - health_read_finished_ns) / 1e6,
                },
                "sensor_age_at_capture_end_ms": sensor_age_ms,
                "camera_skew_ms": camera_skew_ms,
                "camera_to_tf_skew_ms": camera_to_tf_skew_ms,
                "camera_to_joint_skew_ms": camera_to_joint_skew_ms,
                "maximum_state_camera_skew_ms": maximum_state_camera_skew_ms,
                "state_pair_skew_ms": abs(tf_timestamp_ns - joint_timestamp_ns) / 1e6,
                "state_camera_anchor_ns": state_camera_anchor_ns,
                "snapshot_pairing_mode": "state_anchor_nearest_camera",
                "images": records,
                **left_state,
                "right_eef_xyz_quaternion_xyzw": pose,
                "right_eef_tf_timestamp_ns": tf_timestamp_ns,
                "right_gripper": gripper,
                "right_joint_health": joint_health,
                "right_body_health": body_health,
                "motion_control_health": motion_control_health,
                "collision_protection": collision_protection,
            }
        )
        return header, payloads


def _read_request(
    connection: socket.socket, buffer: bytearray | None = None
) -> dict[str, Any]:
    # Preserve bytes after a newline across persistent requests.  TCP is a byte
    # stream: one recv may contain multiple complete application requests.
    if buffer is None:
        buffer = bytearray()
    while b"\n" not in buffer:
        chunk = connection.recv(1024)
        if not chunk:
            raise ConnectionError("client closed before sending a request")
        buffer.extend(chunk)
        if len(buffer) > MAX_REQUEST_BYTES and b"\n" not in buffer:
            raise ValueError("request is too large")
    newline = buffer.index(b"\n")
    if newline > MAX_REQUEST_BYTES:
        raise ValueError("request is too large")
    line = bytes(buffer[:newline])
    del buffer[: newline + 1]
    request = json.loads(line.decode("utf-8"))
    if not isinstance(request, dict):
        raise ValueError("request must be a JSON object")
    return request


def _send_packet(connection: socket.socket, header: dict[str, Any], blobs: list[bytes]) -> None:
    packet_header = {
        **header,
        "bridge_response_ready_monotonic_ns": time.monotonic_ns(),
        "bridge_response_payload_bytes": sum(map(len, blobs)),
    }
    payload = json.dumps(packet_header, separators=(",", ":"), allow_nan=False).encode("utf-8")
    buffers = [memoryview(item) for item in (struct.pack("!I", len(payload)), payload, *blobs)]
    if not hasattr(connection, "sendmsg"):
        connection.sendall(b"".join(buffers))
        return
    # One scatter/gather write starts the full response without allocating and
    # copying a second JPEG pair.  sendmsg can write only part of a TCP packet.
    while buffers:
        sent = connection.sendmsg(buffers)
        if sent <= 0:
            raise ConnectionError("connection closed while sending bridge response")
        while buffers and sent >= len(buffers[0]):
            sent -= len(buffers[0])
            buffers.pop(0)
        if buffers and sent:
            buffers[0] = buffers[0][sent:]


def save_verification_failure(directory, before, after, request, evidence, error):
    """Persist the actual compared frames; never reconstruct evidence from later images."""
    root = Path(directory) / (str(time.monotonic_ns()) + "_" + uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    report = dict(
        error=str(error),
        request=request,
        comparison=evidence,
        before=before.metadata,
        after=after.metadata,
        motor_commands_sent=0,
    )
    (root / "comparison.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    for name in ("head_color_rgb", "hand_right_rgb"):
        old, new = getattr(before, name), getattr(after, name)
        diff = np.abs(old.astype(np.int16) - new.astype(np.int16)).astype(np.uint8)
        for suffix, pixels in (("before", old), ("after", new), ("difference", diff)):
            if not cv2.imwrite(
                str(root / f"{name}_{suffix}.png"), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            ):
                raise OSError("failed to save comparison image")
    return str(root)


def _serve(source: G2RightObservationSource, host: str, port: int) -> None:
    stop = False

    def request_stop(_signum: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    def handle(connection, peer):
        with connection:
            # Keep a tunnel channel open for repeated snapshots.  Opening a
            # fresh SSH channel for every JPEG pair adds hundreds of
            # milliseconds on this robot network.  One-shot clients remain
            # compatible: closing the socket simply exits this loop.
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.settimeout(10.0)
            request_buffer = bytearray()
            while not stop:
                try:
                    request = _read_request(connection, request_buffer)
                except (ConnectionError, socket.timeout):
                    break
                try:
                    operation = request.get("op")
                    if operation == "info":
                        _send_packet(connection, source.info(), [])
                    elif operation == "state":
                        with source.snapshot_lock:
                            header = source.state()
                        _send_packet(connection, header, [])
                    elif operation == "verify_stationary":
                        _send_packet(connection, source.verify_stationary(request), [])
                    elif operation == "snapshot":
                        header, blobs = source.cached_snapshot()
                        _send_packet(connection, header, blobs)
                    else:
                        raise ValueError(
                            "unsupported operation; allowed: info, state, snapshot, verify_stationary"
                        )
                except Exception as error:
                    from g2_continuous_contract import SceneChangedError

                    _send_packet(
                        connection,
                        {
                            "schema": SCHEMA,
                            "status": "ERROR",
                            "error_code": "SCENE_CHANGED" if isinstance(error, SceneChangedError) else "BRIDGE_ERROR",
                            "error": f"{type(error).__name__}: {error}",
                            "control_api_exposed": False,
                            "live_execution_enabled": False,
                            "motor_commands_sent": 0,
                            "images": [],
                            "peer": str(peer[0]),
                        },
                        [],
                    )

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((host, port))
        listener.listen(4)
        listener.settimeout(0.5)
        print(json.dumps({"event": "ready", **source.info(), "bind": f"{host}:{port}"}), flush=True)
        while not stop:
            try:
                connection, peer = listener.accept()
            except socket.timeout:
                continue
            threading.Thread(target=handle, args=(connection, peer), daemon=True).start()


def read_robot_id() -> str:
    path = Path("/data/version/aid_info.yaml")
    if not path.is_file():
        return "unknown"
    for line in path.read_text().splitlines():
        key, separator, value = line.partition(":")
        if separator and key.strip() == "AID":
            return value.strip().strip("\"'")
    return "unknown"


def main() -> None:
    args = parse_args()
    if args.expected_robot_id and read_robot_id() != args.expected_robot_id:
        raise ValueError(
            f"robot AID mismatch: expected {args.expected_robot_id}, got {read_robot_id()}"
        )
    _require_loopback(args.bind_host)
    if not 1 <= args.port <= 65535:
        raise ValueError("port must be in 1..65535")
    if (
        args.camera_timeout_ms <= 0
        or args.max_camera_skew_ms <= 0
        or args.max_state_camera_skew_ms <= 0
    ):
        raise ValueError("camera timeouts and skew limit must be positive")
    if args.model_input_jpeg_quality != 0 and not (80 <= args.model_input_jpeg_quality <= 100):
        raise ValueError("--model-input-jpeg-quality must be 0 or in [80, 100]")

    import agibot_gdk  # Imported only on the G2 runtime after env.sh is sourced.

    if agibot_gdk.gdk_init() != agibot_gdk.GDKRes.kSuccess:
        raise RuntimeError("agibot_gdk.gdk_init failed")
    source = None
    try:
        source = G2RightObservationSource(
            agibot_gdk,
            timeout_ms=args.camera_timeout_ms,
            max_camera_skew_ms=args.max_camera_skew_ms,
            max_state_camera_skew_ms=args.max_state_camera_skew_ms,
            model_input_jpeg_quality=args.model_input_jpeg_quality,
            gripper_joint_name=args.gripper_joint_name,
            gripper_feedback_encoding=args.gripper_feedback_encoding,
            include_left_observation=args.include_left_observation,
        )
        time.sleep(args.gdk_warmup_s)
        # Do not make a transient controller latch fatal to this resident,
        # read-only service.  The first task still has to pass the controller
        # PREPARE gate, and its policy client requests a fresh snapshot before
        # any executor command can be submitted.
        source.snapshot_count = 0
        _serve(source, args.bind_host, args.port)
    finally:
        if source is not None:
            source.image_executor.shutdown(wait=True, cancel_futures=True)
            source.robot.close_monitor()
            source.clock.close()
        agibot_gdk.gdk_release()


if __name__ == "__main__":
    main()
