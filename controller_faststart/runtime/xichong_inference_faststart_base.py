"""MQTT bridge for the Xichong VLA inference worker on the 4090 host."""

import json
import os
import threading
import time
import uuid

import paho.mqtt.client as mqtt


MQTT_BROKER = os.environ.get("XICHONG_MQTT_BROKER", "127.0.0.1")
MQTT_PORT = int(os.environ.get("XICHONG_MQTT_PORT", "1883"))
MQTT_REQUEST_TOPIC = "/wxf/agi1/xichong-faststart/request"
MQTT_STATUS_TOPIC = "/wxf/agi1/xichong-faststart/status"
MQTT_AVAILABILITY_TOPIC = "/wxf/agi1/xichong-faststart/availability"
RUNTIME_VARIANT = "faststart_20261104"
MQTT_CONNECT_TIMEOUT_S = 10.0
MQTT_READY_TIMEOUT_S = 120.0
MQTT_TASK_TIMEOUT_S = 900.0
ROBOT_NAME = "AGI1"
ROBOT_ID = "G2A0104C300331"
INFERENCE_PROFILE = "H4_x2"
MODEL_ACTIONS_PER_WINDOW = 4
CONTROL_SAMPLES_PER_ACTION = 2


class XichongInferenceSession:
    """Prepare the remote VLA worker, then start one inference task."""

    def __init__(
        self,
        inference_profile=INFERENCE_PROFILE,
        model_actions_per_window=MODEL_ACTIONS_PER_WINDOW,
        control_samples_per_action=CONTROL_SAMPLES_PER_ACTION,
    ):
        if not inference_profile:
            raise ValueError("inference_profile 不能为空")
        if model_actions_per_window <= 0 or control_samples_per_action <= 0:
            raise ValueError("推理窗口和控制采样参数必须为正整数")
        self.inference_profile = str(inference_profile)
        self.model_actions_per_window = int(model_actions_per_window)
        self.control_samples_per_action = int(control_samples_per_action)
        self.task_id = "wxf-%s" % uuid.uuid4().hex
        self.created_at = time.monotonic()
        self.prepare_sent_at = None
        self.prepared_at = None
        self.navigation_started_at = None
        self.navigation_finished_at = None
        self.start_sent_at = None
        self.running_at = None
        self._last_availability = None
        self.connected = threading.Event()
        self.ready = threading.Event()
        self.prepared = threading.Event()
        self.finished = threading.Event()
        self.result = {}
        self.prepare_sent = False
        self.completed = False

        self.client = mqtt.Client(client_id="wxf-faststart-ipc-%s" % uuid.uuid4().hex[:12])
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if rc != 0:
            self.result.update(status="FAILED", error="MQTT connect rc=%s" % rc)
            self.finished.set()
            return
        client.subscribe(MQTT_AVAILABILITY_TOPIC, qos=1)
        client.subscribe(MQTT_STATUS_TOPIC, qos=1)
        self.connected.set()

    def _on_disconnect(self, client, userdata, rc, properties=None):
        if rc != 0 and not self.finished.is_set():
            self.result.update(status="FAILED", error="MQTT disconnected rc=%s" % rc)
            self.finished.set()

    def _on_message(self, client, userdata, message):
        try:
            payload = json.loads(message.payload.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            print("[inference] 忽略无效 MQTT 消息: %s" % exc)
            return

        if message.topic == MQTT_AVAILABILITY_TOPIC:
            if payload.get("robot") != ROBOT_NAME or payload.get("robot_id") != ROBOT_ID:
                return
            if (
                payload.get("status") == "READY"
                and payload.get("model_loaded") is True
            ):
                if (
                    payload.get("inference_profile") != self.inference_profile
                    or payload.get("model_actions_per_window") != self.model_actions_per_window
                    or payload.get("control_samples_per_action") != self.control_samples_per_action
                ):
                    self.result.update(
                        status="FAILED",
                        error="4090 推理配置与 %s 总控不匹配" % self.inference_profile,
                    )
                    self.finished.set()
                else:
                    self.ready.set()
            elif payload.get("status") in ("BUSY", "LOADING"):
                # 多轮运行时，上一轮 DONE 后 worker 仍需约数秒清理。这里应等待
                # retained READY，而不是把正常的 BUSY 清理窗口误判成任务失败。
                self.ready.clear()
            elif payload.get("status") == "OFFLINE":
                self.ready.clear()
                if not self.finished.is_set():
                    self.result.update(status="FAILED", error="4090 铣冲推理 worker 已离线")
                    self.finished.set()
            availability = payload.get("status")
            if availability != self._last_availability:
                print("[inference] worker availability=%s" % availability)
                self._last_availability = availability
            return

        if message.topic != MQTT_STATUS_TOPIC or payload.get("task_id") != self.task_id:
            return
        status = payload.get("status")
        print("[inference] task=%s status=%s" % (self.task_id, status))
        if payload.get("inference_profile") != self.inference_profile:
            self.result.update(
                status="FAILED",
                error="任务状态的推理配置与 %s 不匹配" % self.inference_profile,
            )
            self.finished.set()
            return
        if status == "PREPARED":
            if self.prepared_at is None:
                self.prepared_at = time.monotonic()
            self.prepared.set()
        elif status == "RUNNING":
            if self.running_at is None:
                self.running_at = time.monotonic()
        if status in ("DONE", "FAILED", "CANCELLED", "BUSY"):
            self.result.clear()
            self.result.update(payload)
            self.finished.set()

    def _publish(self, command):
        request = {
            "cmd": command,
            "task_id": self.task_id,
            "robot": ROBOT_NAME,
            "robot_id": ROBOT_ID,
            "scene": "xichong_place",
            "runtime_variant": RUNTIME_VARIANT,
            "inference_profile": self.inference_profile,
            "model_actions_per_window": self.model_actions_per_window,
            "control_samples_per_action": self.control_samples_per_action,
            "requested_at": time.time(),
        }
        info = self.client.publish(
            MQTT_REQUEST_TOPIC,
            json.dumps(request, ensure_ascii=False),
            qos=1,
            retain=False,
        )
        info.wait_for_publish(timeout=5.0)
        if not info.is_published():
            raise RuntimeError("铣冲推理 %s 发布失败" % command)

    def prepare(self):
        ready_wait_started = time.monotonic()
        self.client.connect(MQTT_BROKER, MQTT_PORT, keepalive=30)
        self.client.loop_start()
        if not self.connected.wait(MQTT_CONNECT_TIMEOUT_S):
            raise RuntimeError("连接本机 MQTT broker 超时")
        if self.finished.is_set():
            raise RuntimeError(self.result.get("error", "MQTT 连接失败"))
        deadline = time.monotonic() + MQTT_READY_TIMEOUT_S
        while not self.ready.is_set():
            if self.finished.is_set():
                raise RuntimeError("4090 铣冲推理 worker 不可用: %s" % self.result)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("4090 铣冲推理 worker 未就绪，未发送推理请求")
            self.ready.wait(min(0.1, remaining))
        if self.finished.is_set():
            raise RuntimeError("4090 铣冲推理 worker 不可用: %s" % self.result)
        self.prepare_sent = True
        self.prepare_sent_at = time.monotonic()
        try:
            self._publish("PREPARE")
        except Exception:
            self.prepare_sent = False
            raise
        print(
            "[inference] worker READY 等待 %.3fs；已发送 PREPARE，桥接准备与点位 13 导航并行: %s"
            % (self.prepare_sent_at - ready_wait_started, self.task_id)
        )

    def mark_navigation_started(self):
        self.navigation_started_at = time.monotonic()
        print("[timing] GO(13) 开始")

    def mark_navigation_finished(self):
        self.navigation_finished_at = time.monotonic()
        print("[timing] GO(13) 到位")

    @staticmethod
    def _duration(started, finished):
        if started is None or finished is None:
            return None
        return max(0.0, finished - started)

    def _print_timing(self):
        values = (
            ("PREPARE→PREPARED", self.prepare_sent_at, self.prepared_at),
            ("GO(13)导航", self.navigation_started_at, self.navigation_finished_at),
            ("GO(13)到位→START", self.navigation_finished_at, self.start_sent_at),
            ("START→RUNNING确认", self.start_sent_at, self.running_at),
            ("GO(13)到位→RUNNING确认", self.navigation_finished_at, self.running_at),
        )
        parts = []
        for label, started, finished in values:
            duration = self._duration(started, finished)
            if duration is not None:
                parts.append("%s=%.3fs" % (label, duration))
        if parts:
            print("[timing] " + ", ".join(parts))

    def start_and_wait(self):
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
        print("[inference] 点位 13 已到位，已发送 START: %s" % self.task_id)
        if not self.finished.wait(MQTT_TASK_TIMEOUT_S):
            raise RuntimeError("铣冲推理超时: task_id=%s" % self.task_id)
        if self.result.get("status") != "DONE":
            self._print_timing()
            raise RuntimeError("铣冲推理未完成: %s" % self.result)
        self.completed = True
        self._print_timing()
        print("[inference] 铣冲推理完成: %s" % self.task_id)

    def close(self, wait_for_cleanup=False, cleanup_timeout_s=45.0):
        cancel_sent = False
        if self.prepare_sent and not self.completed and self.connected.is_set():
            try:
                # 只接受 CANCEL 之后新发布的 READY，不能复用启动时的旧 READY。
                self.ready.clear()
                self._publish("CANCEL")
                cancel_sent = True
            except Exception as exc:
                print("[inference] CANCEL 发送失败: %s" % exc)
        if cancel_sent and wait_for_cleanup:
            deadline = time.monotonic() + cleanup_timeout_s
            while time.monotonic() < deadline:
                if (
                    self.result.get("robot_side_cleanup_complete") is True
                    or self.ready.is_set()
                ):
                    print("[inference] Ctrl+C 后机器人侧清理已完成")
                    break
                time.sleep(0.05)
            else:
                print("[inference] 警告：等待机器人侧清理超时")
        self.client.loop_stop()
        self.client.disconnect()
