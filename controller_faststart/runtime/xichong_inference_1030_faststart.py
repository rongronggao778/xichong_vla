"""Model-1030 guard for the existing Xichong MQTT session.

The independent base owns the test MQTT topics, task timing, and cleanup.
Original production modules are neither imported nor mutated.
"""

import json
import os
from pathlib import Path
import queue
import re
import select
import sys
import threading
import termios
import time

from xichong_inference_faststart_base import (
    RUNTIME_VARIANT,
    CONTROL_SAMPLES_PER_ACTION,
    INFERENCE_PROFILE,
    MODEL_ACTIONS_PER_WINDOW,
    MQTT_AVAILABILITY_TOPIC,
    MQTT_REQUEST_TOPIC,
    MQTT_STATUS_TOPIC,
    MQTT_TASK_TIMEOUT_S,
    ROBOT_ID,
    ROBOT_NAME,
    XichongInferenceSession as _OriginalSession,
)


EXPECTED_MODEL_PATH = "/home/minth/xichong_agi1_model_1030_local/models/model_1030"
IDENTITY_FILE = Path(__file__).with_name("xichong_model_1030_faststart.json")
_IDENTITY_KEYS = {"schema", "model_path", "checkpoint_fingerprint"}
OPERATOR_CONFIRMATION_PROTOCOL = 1
OPERATOR_CONFIRMATION_TIMEOUT_S = 120.0


def parse_operator_decision(text):
    """Empty input never grants permission; this function has no side effects."""
    if not isinstance(text, str):
        return None
    return {"y": "confirm", "确认": "confirm", "n": "reject", "拒绝": "reject",
            "cancel": "cancel", "取消": "cancel"}.get(text.strip().lower())


def validate_checkpoint_identity(identity):
    """Validate identity data without file, network, or robot access."""
    if not isinstance(identity, dict) or set(identity) != _IDENTITY_KEYS:
        raise ValueError("模型身份必须包含且仅包含 schema、model_path、checkpoint_fingerprint")
    if type(identity["schema"]) is not int or identity["schema"] != 1:
        raise ValueError("模型身份 schema 必须为整数 1")
    if identity["model_path"] != EXPECTED_MODEL_PATH:
        raise ValueError("模型路径必须为 %s" % EXPECTED_MODEL_PATH)
    fingerprint = identity["checkpoint_fingerprint"]
    if not isinstance(fingerprint, str) or re.fullmatch(r"[0-9a-f]{64}", fingerprint) is None:
        raise ValueError("checkpoint_fingerprint 必须为 64 位小写十六进制字符串")
    return dict(identity)


def validate_worker_checkpoint_identity(payload, expected_checkpoint_identity):
    """Return the verified READY identity, or raise ValueError; no side effects."""
    expected = validate_checkpoint_identity(expected_checkpoint_identity)
    if not isinstance(payload, dict):
        raise ValueError("Worker READY 消息必须为 JSON 对象")
    if payload.get("model_path") != expected["model_path"]:
        raise ValueError("Worker READY 的 model_path 与 model_1030 不匹配")
    if payload.get("runtime_variant") != RUNTIME_VARIANT:
        raise ValueError("Worker READY 不是 faststart_20261104 缩时测试版本")
    actual = validate_checkpoint_identity(payload.get("checkpoint_identity"))
    if actual != expected:
        raise ValueError("Worker READY 的 checkpoint_identity 与已固定的 model_1030 不匹配")
    return actual


class XichongInferenceSession(_OriginalSession):
    """Require the pinned new checkpoint before using the original session."""

    def __init__(
        self,
        inference_profile=INFERENCE_PROFILE,
        model_actions_per_window=MODEL_ACTIONS_PER_WINDOW,
        control_samples_per_action=CONTROL_SAMPLES_PER_ACTION,
        expected_checkpoint_identity=None,
        operator_confirmation_required=False,
        operator_input=None,
        operator_confirmation_timeout_s=OPERATOR_CONFIRMATION_TIMEOUT_S,
    ):
        if type(operator_confirmation_required) is not bool:
            raise ValueError("operator_confirmation_required 必须为布尔值")
        if (type(operator_confirmation_timeout_s) not in (int, float)
                or not 0 < operator_confirmation_timeout_s <= OPERATOR_CONFIRMATION_TIMEOUT_S):
            raise ValueError("操作员确认超时必须在 (0, 120] 秒")
        if operator_input is not None and not callable(operator_input):
            raise ValueError("operator_input 必须为可调用对象")
        self.operator_confirmation_required = operator_confirmation_required
        self.operator_input = operator_input
        self.operator_confirmation_timeout_s = float(operator_confirmation_timeout_s)
        self._confirmation_queue = queue.Queue()
        self._confirmation_lock = threading.Lock()
        self._confirmation_requests = {}
        self._operator_decisions = {}
        if expected_checkpoint_identity is None:
            with IDENTITY_FILE.open(encoding="utf-8") as identity_file:
                expected_checkpoint_identity = json.load(identity_file)
        self.expected_checkpoint_identity = validate_checkpoint_identity(
            expected_checkpoint_identity
        )
        self.verified_checkpoint_identity = None
        super().__init__(
            inference_profile=inference_profile,
            model_actions_per_window=model_actions_per_window,
            control_samples_per_action=control_samples_per_action,
        )

    def _fail_identity_check(self, error):
        self.ready.clear()
        self.verified_checkpoint_identity = None
        self.result.clear()
        self.result.update(status="FAILED", error=str(error))
        self.finished.set()

    def _on_message(self, client, userdata, message):
        try:
            payload = json.loads(message.payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            print("[inference] 忽略无效 MQTT 消息: %s" % exc)
            return
        if not isinstance(payload, dict):
            print("[inference] 忽略非 JSON 对象的 MQTT 消息")
            return

        if (
            message.topic == MQTT_AVAILABILITY_TOPIC
            and payload.get("robot") == ROBOT_NAME
            and payload.get("robot_id") == ROBOT_ID
        ):
            status = payload.get("status")
            if status == "READY" and payload.get("model_loaded") is True:
                try:
                    identity = validate_worker_checkpoint_identity(
                        payload, self.expected_checkpoint_identity
                    )
                except ValueError as exc:
                    self._fail_identity_check(exc)
                    return
                if self.operator_confirmation_required and (
                    payload.get("operator_confirmation_required") is not True
                    or type(payload.get("operator_confirmation_protocol")) is not int
                    or payload.get("operator_confirmation_protocol") != OPERATOR_CONFIRMATION_PROTOCOL
                ):
                    self._fail_identity_check("Worker 未声明两阶段操作员确认协议 1，禁止启动")
                    return
                if (
                    payload.get("inference_profile") != self.inference_profile
                    or payload.get("model_actions_per_window") != self.model_actions_per_window
                    or payload.get("control_samples_per_action") != self.control_samples_per_action
                ):
                    self._fail_identity_check(
                        ValueError("4090 推理配置与 %s 总控不匹配" % self.inference_profile)
                    )
                    return
                # Publish the verified state before the parent sets ready.
                # Event.set() wakes prepare() on the workflow thread, which
                # may immediately call _publish("PREPARE") before this MQTT
                # callback returns. Setting identity afterward creates a race.
                if not self.finished.is_set():
                    self.verified_checkpoint_identity = identity
            elif status in ("LOADING", "OFFLINE") or status == "READY":
                # BUSY is normal after PREPARE and must preserve the verified
                # identity through START; loading/offline invalidate it.
                self.ready.clear()
                self.verified_checkpoint_identity = None

        task_status = (
            message.topic == MQTT_STATUS_TOPIC and payload.get("task_id") == self.task_id
        )
        if task_status and self.operator_confirmation_required:
            if payload.get("status") == "WAITING_OPERATOR_CONFIRMATION":
                try:
                    self._queue_confirmation(payload)
                except ValueError as exc:
                    self._fail_identity_check(exc)
                    return
            elif payload.get("status") == "DONE":
                try:
                    self._validate_operator_completion(payload)
                except (ValueError, ImportError) as exc:
                    self._fail_identity_check("Worker DONE 放置确认无效: %s" % exc)
                    return

        if (
            message.topic == MQTT_STATUS_TOPIC
            and payload.get("task_id") == self.task_id
            and payload.get("status") == "DONE"
            and payload.get("robot_side_cleanup_complete") is not True
        ):
            self._fail_identity_check("Worker DONE 未确认 robot_side_cleanup_complete=true")
            return

        super()._on_message(client, userdata, message)
        if self.finished.is_set():
            # READY may still acknowledge cleanup to the original close(),
            # but a finished task must never regain permission to publish.
            self.verified_checkpoint_identity = None

    def _publish(self, command):
        if command in ("PREPARE", "START"):
            if (
                self.finished.is_set()
                or self.verified_checkpoint_identity != self.expected_checkpoint_identity
            ):
                raise RuntimeError("尚未核实 model_1030 的 Worker READY 身份，未发送 %s" % command)
        # CANCEL is deliberately allowed even after identity verification fails.
        if self.operator_confirmation_required:
            return self._publish_packet(command)
        return super()._publish(command)

    def _queue_confirmation(self, payload):
        """MQTT callback only validates/queues; terminal input stays on workflow thread."""
        if self.finished.is_set():
            return
        if (payload.get("robot") != ROBOT_NAME or payload.get("robot_id") != ROBOT_ID
                or payload.get("inference_profile") != self.inference_profile):
            raise ValueError("操作员确认任务的机器人或推理配置不匹配")
        request = payload.get("operator_confirmation")
        if not isinstance(request, dict):
            raise ValueError("操作员确认请求必须为 JSON 对象")
        for key in ("confirmation_id", "executor_epoch"):
            value = request.get(key)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
                raise ValueError("操作员确认 %s 必须为独立的 32 位标识" % key)
        if request.get("stage") not in ("release", "placement"):
            raise ValueError("操作员确认 stage 必须为 release 或 placement")
        if request.get("task_id") != self.task_id:
            raise ValueError("操作员确认 task_id 不匹配")
        if validate_checkpoint_identity(request.get("checkpoint_identity")) != self.expected_checkpoint_identity:
            raise ValueError("操作员确认模型身份不匹配")
        if (not isinstance(request.get("prompt"), str) or not request["prompt"].strip()
                or len(request["prompt"]) > 2000):
            raise ValueError("操作员确认缺少有效的现场检查提示")
        if type(request.get("requested_monotonic_ns")) is not int or request["requested_monotonic_ns"] <= 0:
            raise ValueError("操作员确认缺少有效请求时间")
        request = json.loads(json.dumps(request, allow_nan=False))
        identifier = request["confirmation_id"]
        with self._confirmation_lock:
            previous = self._confirmation_requests.get(identifier)
            if previous is not None:
                if previous != request:
                    raise ValueError("重复操作员确认标识携带不同请求，禁止重放")
                return
            self._confirmation_requests[identifier] = request
        self._confirmation_queue.put(request)

    def _publish_packet(self, command, **extra):
        request = dict(
            cmd=command, task_id=self.task_id, robot=ROBOT_NAME, robot_id=ROBOT_ID,
            scene="xichong_place", inference_profile=self.inference_profile,
            runtime_variant=RUNTIME_VARIANT,
            model_actions_per_window=self.model_actions_per_window,
            control_samples_per_action=self.control_samples_per_action,
            requested_at=time.time(), checkpoint_identity=dict(self.expected_checkpoint_identity),
            expected_checkpoint_identity=dict(self.expected_checkpoint_identity),
            operator_confirmation_required=True,
            operator_confirmation_protocol=OPERATOR_CONFIRMATION_PROTOCOL,
        )
        request.update(extra)
        info = self.client.publish(MQTT_REQUEST_TOPIC, json.dumps(request, ensure_ascii=False),
                                   qos=1, retain=False)
        info.wait_for_publish(timeout=5.0)
        if not info.is_published():
            raise RuntimeError("铣冲推理 %s 发布失败" % command)

    def _publish_operator_confirmation(self, request, decision):
        if decision not in ("confirm", "reject", "cancel"):
            raise ValueError("无效的操作员确认决定")
        if self.finished.is_set():
            raise RuntimeError("任务已结束，未发布操作员决定")
        if decision == "confirm" and self.verified_checkpoint_identity != self.expected_checkpoint_identity:
            raise RuntimeError("Worker 模型身份已失效，未发布操作员批准")
        with self._confirmation_lock:
            # Commit before publish: a fast DONE callback may arrive before
            # publish() returns, just as READY can race prepare().
            self._operator_decisions[request["confirmation_id"]] = decision
        self._publish_packet("OPERATOR_CONFIRM", confirmation_id=request["confirmation_id"],
                             stage=request["stage"], decision=decision)

    def _validate_operator_completion(self, payload):
        from g2_operator_placement_gate import validate_placement_verification

        if payload.get("robot_side_cleanup_complete") is not True:
            raise ValueError("缺少 robot_side_cleanup_complete=true")
        proof = validate_placement_verification(
            payload.get("placement_verification"), self.task_id, self.expected_checkpoint_identity
        )
        with self._confirmation_lock:
            for stage in ("release", "placement"):
                evidence = proof[stage + "_confirmation"]
                identifier = evidence["confirmation_id"]
                request = self._confirmation_requests.get(identifier)
                if (request is None or self._operator_decisions.get(identifier) != "confirm"
                        or any(evidence.get(key) != value for key, value in request.items())):
                    raise ValueError("DONE 的 %s 证据不是本总控操作员确认的原请求" % stage)

    def _read_operator_decision(self, request, deadline):
        terminal_fd = None
        if self.operator_input is None:
            if not sys.stdin.isatty():
                raise RuntimeError("当前没有交互终端，已拒绝自动确认；请使用可交互终端运行总控")
            terminal_fd = sys.stdin.fileno()
            # Each physical inspection needs input typed after its own prompt.
            # Never carry a pretyped second 'y' across release and placement.
            # os.read below also avoids TextIOWrapper prefetching later lines.
            termios.tcflush(terminal_fd, termios.TCIFLUSH)
        input_buffer = bytearray()
        print("\n[inference] %s\n任务 %s，阶段 %s，确认编号 %s\n"
              "请输入 y / 确认 批准，n / 拒绝 中止；直接回车不批准（最多 %.0f 秒）："
              % (request["prompt"], self.task_id, request["stage"],
                 request["confirmation_id"], self.operator_confirmation_timeout_s), flush=True)
        while not self.finished.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("操作员确认超过 %.0f 秒，未授权" % self.operator_confirmation_timeout_s)
            if self.operator_input is not None:
                text = self.operator_input(dict(request))
            else:
                if b"\n" not in input_buffer:
                    readable, _, _ = select.select([terminal_fd], [], [], min(0.1, remaining))
                    if not readable:
                        continue
                    data = os.read(terminal_fd, 4096)
                    if not data:
                        raise EOFError("操作员输入终端已关闭，未授权")
                    input_buffer.extend(data)
                    if len(input_buffer) > 4096:
                        raise ValueError("操作员输入过长，未授权")
                    if b"\n" not in input_buffer:
                        continue
                line, _, remainder = input_buffer.partition(b"\n")
                input_buffer = bytearray(remainder)
                text = line.decode("utf-8")
            if self.finished.is_set():
                raise RuntimeError("等待操作员输入时任务已结束")
            decision = parse_operator_decision(text)
            if decision is not None:
                return decision
            print("[inference] 输入无效；回车不授权。请输入 y / 确认 或 n / 拒绝。", flush=True)
            self.finished.wait(min(0.05, remaining))
        raise RuntimeError("等待操作员输入时任务已结束")

    def start_and_wait(self):
        if not self.operator_confirmation_required:
            return super().start_and_wait()
        deadline = time.monotonic() + 90.0
        while not self.prepared.is_set():
            if self.finished.is_set():
                raise RuntimeError("铣冲推理准备失败: %s" % self.result)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("铣冲推理桥接准备超时: task_id=%s" % self.task_id)
            self.finished.wait(min(0.05, remaining))
        if self.finished.is_set():
            raise RuntimeError("铣冲推理准备失败: %s" % self.result)
        self.start_sent_at = time.monotonic()
        self._publish("START")
        print("[inference] 已发送 START；松爪前与落座后均须现场操作员确认: %s" % self.task_id)
        deadline = time.monotonic() + MQTT_TASK_TIMEOUT_S
        while not self.finished.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("铣冲推理超时: task_id=%s" % self.task_id)
            try:
                request = self._confirmation_queue.get(timeout=min(0.05, remaining))
            except queue.Empty:
                continue
            try:
                decision = self._read_operator_decision(
                    request, min(deadline, time.monotonic() + self.operator_confirmation_timeout_s)
                )
                self._publish_operator_confirmation(request, decision)
            except BaseException:
                if not self.finished.is_set():
                    try:
                        self._publish_operator_confirmation(request, "cancel")
                    except Exception as error:
                        print("[inference] 操作员取消发送失败: %s" % error)
                raise
            if decision != "confirm":
                raise RuntimeError("操作员在 %s 阶段%s；工艺未完成" %
                                   (request["stage"], "拒绝" if decision == "reject" else "取消"))
        if self.result.get("status") != "DONE":
            self._print_timing()
            raise RuntimeError("铣冲推理未完成: %s" % self.result)
        self._validate_operator_completion(self.result)
        self.completed = True
        self._print_timing()
        print("[inference] 松爪、现场落座确认及机器人清理均完成: %s" % self.task_id)
