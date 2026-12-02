#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""PLC 联动、带右臂抓取视觉纠偏的单周期取放货总控。

一、程序定位
============
本文件是整机流程入口，组合了四类能力：

1. ``pick_place_pipeline_v2.py`` 中已验证并按现场工艺调整的 0～20 步取放货时序与运动参数；
2. ``Minth.G2`` 封装的导航、底盘相对运动、夹爪和末端偏移；
3. ``plc_s7_service.py`` 提供的 PLC/MQTT 桥接；
4. ``vision_helper.py`` + ``vision_pick_correction.py`` 提供的右臂抓取纠偏。

本程序只运行一个工艺周期；任一关键动作、PLC 通信或视觉检查失败时，
默认立即中止后续步骤，并尝试清除 PLC 流程输出位。

二、工艺时序
============

  0 打开夹爪 -> 1 WBC 待机 -> 2 导航抓取点
  -> 等待 PLC ``loading_pick_ready``
  -> 3 WBC 预抓取 -> 3V 右臂预抓取视觉纠偏
  -> 4 WBC 抓取姿态 -> 4V 右臂抓取视觉纠偏 -> 5 合爪
  -> 6 抬升 -> 7 待机 -> 8 相机检测姿态 -> 9 待机
  -> 10 后退 -> 脉冲 ``loading_pick_done``
  -> 11 旋转 -> 等待 PLC ``unloading_place_ready`` -> 12 导航放置点
  -> 13 WBC 预放置1 -> 14 WBC 放货抬升 -> 15 WBC 放货
  -> 16 张爪 -> 17 右末端下降 -> 18 右末端沿 base X- 后退 100mm
  -> 19 待机 -> 20 后退 -> 脉冲 ``unloading_place_done``
  -> 清除 ``robot_auto_running``。

重要：取料视觉分别插入在步骤 3 和步骤 4 之后，两阶段使用不同
参考文件。步骤 13～20 的放置过程完全使用网页示教器保存的
WBC 动作，不拍照、不计算偏差、不下发视觉 OFFSET。

三、PLC 信号与所有权
===================

PLC -> 机器人（DB300.DBB2）：

* DBX2.0 ``plc_heartbeat``：PLC 心跳；
* DBX2.1 ``loading_pick_ready``：允许机器人抓取；
* DBX2.2 ``unloading_place_ready``：允许机器人放置。

机器人 -> PLC（DB300.DBB0）：

* DBX0.0 ``robot_heartbeat``：常驻 PLC 服务每个扫描周期翻转；
* DBX0.1 ``robot_auto_running``：本总控流程正在运行；
* DBX0.2 ``loading_pick_done``：抓取段完成脉冲；
* DBX0.3 ``unloading_place_done``：放置段完成脉冲。

本程序不创建第二个 Snap7 客户端，只通过 MQTT 向常驻服务读写状态。
DB300.DBB0 由一个服务统一“读-改-写”，避免心跳位和流程位相互覆盖。

四、抓取视觉纠偏
================

``vision_pick_correction.py`` 计算完整 ``base_T_right_end``，所以本程序同时修正
右臂 ``rx/ry/rz`` 平移及 base 固定轴旋转向量，左臂保持当前阶段的 WBC 示教点。预抓取与抓取
分别使用 ``pre_pick_reference.json`` 和 ``pick_reference.json``，两次均采用同一闭环流程：

1. 连拍并计算当前右臂相对抓取基准的 ``base_link`` 平移与旋转残差；
2. 平移与旋转残差分别小于阈值时才认为收敛；
3. 否则分别限制单次平移和旋转向量，再下发右臂联合 OFFSET；
4. 等待手臂稳定后重新观测，最多执行 ``--vision-max-iters`` 次修正；
5. 超限、无码、基准失配或未收敛时，默认终止流程，不闭合夹爪。

本机 ``offset_move_common.py`` 中 OFFSET 的定义是 base 坐标 X 向前、Y 向左、
Z 向上，与视觉结果的 ``base_link`` xyz 一致，因此映射为
``x->rx, y->ry, z->rz``。

五、运行前必备条件
==================

* ``wzd-plc-s7.service`` 已运行，且状态中 PLC 连接和 PLC 心跳均正常；
* ``/data/wxf/wxf0721/services/run.sh`` 后端及 MQTT 已运行；
* ``robot_data.db`` 内已重新示教全部工艺 WBC 动作，且每个动作包含 22 个关节；
* 视觉包 ``/home/agi/G2_AprilTag_Placement_0.2.0`` 存在；
* 当前开机已分别生成 ``pre_pick_reference.json`` 和 ``pick_reference.json``；
* 导航定位、急停、运动控制与夹爪状态均正常。

可先用 ``--preflight`` 做无动作检查，或用 ``--dry-run`` 打印整个时序。
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
from pathlib import Path

# runtime/programs 中可能存在 random.py、json.py 等普通示例脚本。Python 直接
# 运行本文件时会默认把脚本目录放在 sys.path[0]，使这些文件意外遮蔽
# 标准库（已在77机器人遇到 random.py 遮蔽标准库）。本程序不从自身
# 目录隐式导入模块，所以在导入 Paho 前安全移除该目录，后续再显式
# 加入工艺目录、视觉目录和 Minth 目录。
HERE = Path(__file__).resolve().parent
_safe_sys_path = []
for _entry in sys.path:
    try:
        _resolved = Path(_entry or os.getcwd()).resolve()
    except Exception:
        _resolved = None
    if _resolved != HERE:
        _safe_sys_path.append(_entry)
sys.path[:] = _safe_sys_path

import paho.mqtt.client as mqtt

# ---------------------------------------------------------------------------
# 资源路径。本文件可以放在 /data/wzd/wzd1，也可放在
# /data/wxf/wxf0721/runtime/programs。因此不能假设工艺基准和视觉脚本
# 一定与本文件同目录，需要在导入前显式设置搜索路径。
# ---------------------------------------------------------------------------
_default_process_dir = (
    HERE if (HERE / "pick_place_pipeline_v2.py").is_file() else Path("/data/wzd/wzd1")
)
PROCESS_DIR = Path(os.environ.get("PICK_PLACE_PROCESS_DIR", str(_default_process_dir)))
if str(PROCESS_DIR) not in sys.path:
    sys.path.insert(0, str(PROCESS_DIR))

# base 只提供经过验证的导航点、后退距离、旋转角度和夹爪值；
# 所有固定姿态已改为 Minth.G2.WBC(动作名)。
import pick_place_pipeline_v2 as base

# 如果程序同目录已有视觉脚本（wzd1 部署）则优先用同目录；
# runtime/programs 部署默认复用 /data/wzd/programs 中的已验证视觉资源。
_default_vision_dir = HERE if (HERE / "vision_helper.py").is_file() else Path("/data/wzd/programs")
VISION_DIR = Path(os.environ.get("PICK_PLACE_VISION_DIR", str(_default_vision_dir)))
if str(VISION_DIR) not in sys.path:
    sys.path.insert(0, str(VISION_DIR))

DEFAULT_PLC_CONFIG = Path("/data/wzd/plc/s7_config.json")
DEFAULT_ROBOT_DB = Path("/data/wxf/wxf0721/datas/robot_data.db")
OFFSET_ENABLE_FILE = Path("/data/wxf/wxf0721/services/offset_motion.enabled")
VISION_PACKAGE = Path("/home/agi/G2_AprilTag_Placement_0.2.0")
VISION_HELPER = VISION_DIR / "vision_helper.py"
VISION_WORKER = VISION_DIR / "vision_pick_correction.py"
VISION_SERVER = VISION_DIR / "vision_pick_correction_server.py"
VISION_PRE_PICK_REFERENCE = VISION_DIR / "pre_pick_reference.json"
VISION_PICK_REFERENCE = VISION_DIR / "pick_reference.json"

# 本程序部署目标。视觉包从其他机器人迁移时，其安全锁中的
# AID/SDK/IK 指纹必须先按本机实际状态完成适配；不允许通过删除
# 校验或直接复制另一台机器人的底层 IK 配置来“绕过”预检。
TARGET_ROBOT_AID = "G2A0104C300331"
VISION_BACKEND = VISION_PACKAGE / "g2_tag_placement" / "gdk_backend.py"
VISION_JOG = VISION_PACKAGE / "g2_tag_placement" / "_jog.py"
IK_CONFIG = Path(
    "/home/agi/app/bin/motion-control/configuration/robot/"
    "G2_t2_crs/ik_solver_tuning/default.yaml"
)
SDK_BINARY = Path(
    "/home/agi/app/gdk/lib/agibot_gdk/"
    "agibot_gdk.cpython-310-aarch64-linux-gnu.so"
)

REQUIRED_READ_SIGNALS = {
    "plc_heartbeat",
    "loading_pick_ready",
    "unloading_place_ready",
}
REQUIRED_WRITE_SIGNALS = {
    "robot_heartbeat",
    "robot_auto_running",
    "loading_pick_done",
    "unloading_place_done",
}

# 重新示教时建议使用下列固定名称。同时也提供命令行参数，现场如果
# 已使用其他名称，可以不改源码直接覆盖。PP=Pick/Place，用前缀避免与
# 机器人原有 WBC 动作（如 hold、WB1）重名。
DEFAULT_WBC_ACTIONS = {
    "standby": "PP_STANDBY",
    "pre_pick": "PP_PRE_PICK",
    "pick": "PP_PICK",
    "lift": "PP_LIFT",
    "cam_check": "PP_CAM_CHECK",
    "pre_place1": "PP_PRE_PLACE1",
    "pre_place_lift": "PP_PRE_PLACE_LIFT",
    "place": "PP_PLACE",
}

# WBC 处理器会同时驱动头 3 + 腰 5 + 双臂 14 = 22 个关节。
# services/joints.py 对缺失键会默认补 0，正式生产中这可能导致突然回零，
# 因此预检必须严格要求每个 WBC 动作包含全部关节。
WBC_JOINT_KEYS = (
    "idx11_head_joint1", "idx12_head_joint2", "idx13_head_joint3",
    "idx01_body_joint1", "idx02_body_joint2", "idx03_body_joint3",
    "idx04_body_joint4", "idx05_body_joint5",
    "idx21_arm_l_joint1", "idx22_arm_l_joint2", "idx23_arm_l_joint3",
    "idx24_arm_l_joint4", "idx25_arm_l_joint5", "idx26_arm_l_joint6",
    "idx27_arm_l_joint7",
    "idx61_arm_r_joint1", "idx62_arm_r_joint2", "idx63_arm_r_joint3",
    "idx64_arm_r_joint4", "idx65_arm_r_joint5", "idx66_arm_r_joint6",
    "idx67_arm_r_joint7",
)


def sha256_file(path: Path):
    """分块计算文件 SHA256，用于核对视觉包绑定的 SDK/IK 版本。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def python_constant(path: Path, name: str):
    """只读取 Python 源码中的字符串常量，不 import/执行被检文件。"""
    text = path.read_text(encoding="utf-8")
    match = re.search(
        rf"^\s*{re.escape(name)}\s*=\s*(['\"])(.*?)\1\s*$",
        text,
        flags=re.MULTILINE,
    )
    return match.group(2) if match else None


def current_boot_id():
    path = Path("/proc/sys/kernel/random/boot_id")
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


class PlcCommunicationError(RuntimeError):
    """MQTT桥、PLC连接或PLC心跳异常。"""


class StepFailed(RuntimeError):
    """机器人动作或视觉纠偏步骤失败。"""


class PreflightError(RuntimeError):
    """正式运行前资源检查失败。"""


class ProcessLock:
    """防止两个总控实例同时消费PLC信号并下发动作。"""

    def __init__(self, path="/tmp/pick_place_pipeline_plc_vision.lock"):
        self.path = path
        self.stream = None

    def acquire(self):
        self.stream = open(self.path, "a+", encoding="utf-8")
        try:
            fcntl.flock(self.stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.stream.close()
            self.stream = None
            raise PreflightError("已有另一个取放货总控实例在运行") from exc
        self.stream.seek(0)
        self.stream.truncate()
        self.stream.write(f"pid={os.getpid()} started={time.time():.3f}\n")
        self.stream.flush()

    def release(self):
        if self.stream is None:
            return
        try:
            fcntl.flock(self.stream, fcntl.LOCK_UN)
        finally:
            self.stream.close()
            self.stream = None


def load_plc_config(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        cfg = json.load(stream)

    read_names = {item["name"] for item in cfg["db_map"]["read"]}
    write_names = {item["name"] for item in cfg["db_map"]["write"]}
    missing_read = REQUIRED_READ_SIGNALS - read_names
    missing_write = REQUIRED_WRITE_SIGNALS - write_names
    if missing_read or missing_write:
        details = []
        if missing_read:
            details.append(f"缺少PLC读取点位 {sorted(missing_read)}")
        if missing_write:
            details.append(f"缺少PLC写入点位 {sorted(missing_write)}")
        raise PreflightError("；".join(details))
    if cfg["plc"].get("allow_writes") is not True:
        raise PreflightError("PLC配置 allow_writes 不是 true")
    return cfg


class MqttPlcController:
    """通过常驻 S7 服务读写流程信号。

    这个类不直接访问 PLC，而是：
      * 订阅 status/signals，获取 PLC 连接、心跳和 ready 位；
      * 发布 set_progress，请求常驻服务更新机器人流程位；
      * 每个机器人动作前后检查状态新鲜度和 PLC 心跳；
      * 写信号后等待 status.rob_state 回读确认。

    因此“MQTT 连上”不等于“PLC 正常”；四项健康条件必须同时
    满足：MQTT 已连接、状态报文未过期、S7 TCP 已连接、PLC 心跳有变化。
    """

    def __init__(self, cfg, startup_wait_s, ack_timeout_s):
        self.cfg = cfg
        self.mqtt_cfg = cfg["mqtt"]
        self.startup_wait_s = startup_wait_s
        self.ack_timeout_s = ack_timeout_s
        cycle_s = max(0.05, float(cfg["plc"].get("cycle_ms", 500)) / 1000.0)
        self.status_stale_s = max(3.0, cycle_s * 6.0)

        self._condition = threading.Condition()
        self._mqtt_connected = False
        self._last_status_at = 0.0
        self._status = {}
        self._inputs = {}
        self._desired_outputs = {
            "robot_auto_running": False,
            "loading_pick_done": False,
            "unloading_place_done": False,
        }

        self.client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=f"pick-place-plc-vision-{os.getpid()}",
        )
        self.client.on_connect = self._on_connect
        self.client.on_disconnect = self._on_disconnect
        self.client.on_message = self._on_message

    def _on_connect(self, client, _userdata, _flags, reason_code, _properties=None):
        rc = int(reason_code.value) if hasattr(reason_code, "value") else int(reason_code)
        with self._condition:
            self._mqtt_connected = rc == 0
            self._condition.notify_all()
        if rc == 0:
            client.subscribe(self.mqtt_cfg["topic_status"], qos=1)
            client.subscribe(self.mqtt_cfg["topic_signal_change"], qos=1)
            print(f"[PLC/MQTT] ✓ 已连接 {self.mqtt_cfg['broker']}:{self.mqtt_cfg['port']}")
        else:
            print(f"[PLC/MQTT] ✗ 连接失败 rc={rc}")

    def _on_disconnect(self, _client, _userdata, _flags, reason_code, _properties=None):
        with self._condition:
            self._mqtt_connected = False
            self._condition.notify_all()
        print(f"[PLC/MQTT] 连接断开 rc={reason_code}")

    def _on_message(self, _client, _userdata, msg):
        try:
            data = json.loads(msg.payload.decode("utf-8"))
        except Exception as exc:
            print(f"[PLC/MQTT] 忽略非法JSON: {exc}")
            return
        if not isinstance(data, dict):
            return
        with self._condition:
            if msg.topic == self.mqtt_cfg["topic_status"]:
                self._status = data
                self._last_status_at = time.monotonic()
                signals = data.get("plc_signals")
                if isinstance(signals, dict):
                    self._inputs.update(signals)
            elif msg.topic == self.mqtt_cfg["topic_signal_change"]:
                if data.get("source") == "plc":
                    self._inputs.update(
                        {k: v for k, v in data.items() if k != "source"}
                    )
            self._condition.notify_all()

    def _health_error_locked(self):
        if not self._mqtt_connected:
            return "MQTT未连接"
        if not self._last_status_at:
            return "尚未收到PLC服务状态"
        age = time.monotonic() - self._last_status_at
        if age > self.status_stale_s:
            return f"PLC服务状态超时 {age:.1f}s"
        if self._status.get("service") != "online":
            return f"PLC服务不在线: {self._status.get('service')}"
        if self._status.get("plc_connected") is not True:
            return "PLC TCP连接未建立"
        if self._status.get("plc_alive") is not True:
            return "PLC心跳未变化"
        if self._status.get("allow_writes") is not True:
            return "PLC服务禁止写入"
        return None

    def connect_until(self):
        broker = self.mqtt_cfg["broker"]
        port = int(self.mqtt_cfg["port"])
        self.client.connect(broker, port, 30)
        self.client.loop_start()
        deadline = None if self.startup_wait_s <= 0 else time.monotonic() + self.startup_wait_s
        last_error = "等待MQTT连接"
        with self._condition:
            while True:
                error = self._health_error_locked()
                if error is None:
                    print("[PLC] ✓ 服务在线、S7已连接、PLC心跳正常")
                    return
                if error != last_error:
                    print(f"[PLC] 等待就绪: {error}")
                    last_error = error
                if deadline is not None and time.monotonic() >= deadline:
                    raise PlcCommunicationError(
                        f"等待PLC服务就绪超时({self.startup_wait_s:.1f}s): {error}"
                    )
                self._condition.wait(timeout=0.2)

    def assert_healthy(self):
        with self._condition:
            error = self._health_error_locked()
        if error:
            raise PlcCommunicationError(error)

    def _outputs_acknowledged_locked(self):
        rob_state = self._status.get("rob_state")
        if not isinstance(rob_state, dict):
            return False
        return all(
            bool(rob_state.get(name)) == bool(value)
            for name, value in self._desired_outputs.items()
        )

    def set_outputs(self, **values):
        unknown = set(values) - set(self._desired_outputs)
        if unknown:
            raise ValueError(f"未知PLC流程输出: {sorted(unknown)}")
        self.assert_healthy()
        normalized = {name: bool(value) for name, value in values.items()}
        self._desired_outputs.update(normalized)
        info = self.client.publish(
            self.mqtt_cfg["topic_set_progress"],
            json.dumps(normalized, ensure_ascii=False),
            qos=1,
        )
        info.wait_for_publish(timeout=max(1.0, self.ack_timeout_s))
        deadline = time.monotonic() + self.ack_timeout_s
        with self._condition:
            while not self._outputs_acknowledged_locked():
                error = self._health_error_locked()
                if error:
                    raise PlcCommunicationError(error)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PlcCommunicationError(
                        f"PLC流程输出确认超时: {self._desired_outputs}"
                    )
                self._condition.wait(timeout=min(0.2, remaining))
        print("[PLC] ✓ " + ", ".join(f"{k}={v}" for k, v in normalized.items()))

    def wait_for_true(self, name, poll_s, timeout_s):
        if name not in REQUIRED_READ_SIGNALS:
            raise ValueError(f"未知PLC输入: {name}")
        deadline = None if timeout_s <= 0 else time.monotonic() + timeout_s
        print(
            f"[PLC] 等待 {name}=True"
            + ("（不设超时）" if deadline is None else f"（超时{timeout_s:.1f}s）")
        )
        last_value = object()
        with self._condition:
            while True:
                error = self._health_error_locked()
                if error:
                    raise PlcCommunicationError(error)
                value = bool(self._inputs.get(name, False))
                if value != last_value:
                    print(f"[PLC] {name}={value}")
                    last_value = value
                if value:
                    print(f"[PLC] ✓ 已收到 {name}=True")
                    return
                if deadline is not None and time.monotonic() >= deadline:
                    raise PlcCommunicationError(f"等待 {name}=True 超时")
                self._condition.wait(timeout=poll_s)

    def pulse_output(self, name, duration_s):
        print(f"[PLC] {name}=True，保持 {duration_s:.1f}s")
        self.set_outputs(**{name: True})
        try:
            deadline = time.monotonic() + duration_s
            while time.monotonic() < deadline:
                self.assert_healthy()
                time.sleep(min(0.2, deadline - time.monotonic()))
        finally:
            self.set_outputs(**{name: False})
        print(f"[PLC] ✓ {name} 已复位")

    def health_snapshot(self):
        """返回最后一帧状态副本，供无动作健康检查打印。"""
        with self._condition:
            return json.loads(json.dumps(self._status, ensure_ascii=False))

    def close(self, clear_outputs=True):
        ok = True
        if clear_outputs:
            try:
                self.set_outputs(
                    robot_auto_running=False,
                    loading_pick_done=False,
                    unloading_place_done=False,
                )
            except Exception as exc:
                ok = False
                print(f"[PLC] ✗ 退出状态清零失败: {exc}")
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:
            pass
        return ok


class DryRunPlcController:
    def connect_until(self):
        print("[PLC][DRY-RUN] 模拟服务在线、PLC心跳正常")

    def assert_healthy(self):
        return

    def set_outputs(self, **values):
        print("[PLC][DRY-RUN] " + ", ".join(f"{k}={bool(v)}" for k, v in values.items()))

    def wait_for_true(self, name, _poll_s, _timeout_s):
        print(f"[PLC][DRY-RUN] 模拟收到 {name}=True")

    def pulse_output(self, name, duration_s):
        print(f"[PLC][DRY-RUN] {name}=True，模拟保持{duration_s:.1f}s后复位")

    def close(self, clear_outputs=True):
        print("[PLC][DRY-RUN] 清除全部流程输出")
        return True


class StandalonePlcController:
    """实机独立运行时的PLC空实现。

    该控制器不读取PLC配置、不创建MQTT客户端，也不读写任何PLC信号。
    FlowRunner仍沿用正式流程的调用顺序，但ready信号在本地立即放行，
    running/done输出仅打印日志，适合无物料监督空跑。
    """

    def connect_until(self):
        print("[PLC][STANDALONE] 已屏蔽PLC连接，使用本地流程模拟")

    def assert_healthy(self):
        return

    def set_outputs(self, **values):
        values_text = ", ".join(f"{k}={bool(v)}" for k, v in values.items())
        print(f"[PLC][STANDALONE] 跳过输出: {values_text}")

    def wait_for_true(self, name, _poll_s, _timeout_s):
        print(f"[PLC][STANDALONE] 本地模拟 {name}=True，立即继续")

    def pulse_output(self, name, duration_s):
        print(
            f"[PLC][STANDALONE] 跳过脉冲输出: "
            f"{name}=True（正式流程保持{duration_s:.1f}s）"
        )

    def close(self, clear_outputs=True):
        print("[PLC][STANDALONE] 无PLC连接和流程位需要清理")
        return True


class VisionAligner:
    """用 vision_helper 多次测量，并通过 Minth.OFFSET 闭环修正右臂六维姿态。

    本类被 FlowRunner 在预抓取与抓取姿态后各调用一次；
    放置阶段没有任何 VisionAligner 调用。
    """

    def __init__(self, args):
        self.args = args
        self._last_raw_norm_mm = None
        self._last_raw_rotation_deg = None

    def resource_errors(self):
        if self.args.vision_mode == "off":
            return []
        errors = []
        for path in (VISION_HELPER, VISION_WORKER, VISION_SERVER):
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(f"视觉脚本缺失或为空: {path}")
        if not VISION_PACKAGE.is_dir():
            errors.append(f"视觉包不存在: {VISION_PACKAGE}")
        references = (
            ("预抓取", VISION_PRE_PICK_REFERENCE, "--teach-pre-pick-reference"),
            ("抓取", VISION_PICK_REFERENCE, "--teach-pick-reference"),
        )
        for label, path, teach_option in references:
            if not path.is_file() or path.stat().st_size == 0:
                errors.append(
                    f"{label}参考不存在: {path}"
                    f"（需在当前开机执行 {teach_option}）"
                )
            else:
                errors.extend(self._reference_errors(path, label))
        errors.extend(self._runtime_fingerprint_errors())
        if self.args.vision_mode == "apply" and not self.args.confirm_right_arm_axis_map:
            errors.append(
                "视觉apply未确认本机OFFSET映射：安全清场后完成实机小步探针，"
                "确认rx/ry/rz分别对应右臂base X/Y/Z且符号一致，"
                "正式运行时再显式加 --confirm-right-arm-axis-map"
            )
        return errors

    def _reference_errors(self, path, label):
        """确保参考属于当前开机。

        从另一台机器人复制过来的 JSON 即使格式正确，也不是本机
        可用标定。rebind 也只能用于“同一机器人、相机未动、标准姿态
        复核通过”的跨重启复用，不能把跨机参考改个 boot_id 后使用。
        """
        try:
            reference = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return [f"{label}参考JSON无法解析: {exc}"]
        if not isinstance(reference, dict):
            return [f"{label}参考必须是JSON对象"]
        stream_id = reference.get("stream_id")
        boot_id = current_boot_id()
        if not isinstance(stream_id, str) or "/" not in stream_id:
            return [f"{label}参考缺少有效stream_id"]
        reference_boot = stream_id.split("/", 1)[0]
        if boot_id and reference_boot != boot_id:
            return [
                f"{label}参考不属于当前开机："
                f"reference boot={reference_boot}, current boot={boot_id}；"
                "本机首次迁移必须在标准抓取姿态重新teach，禁止直接rebind跨机参考"
            ]
        return []

    @staticmethod
    def _runtime_fingerprint_errors():
        """核对视觉包的机器人身份与运行文件安全锁。"""
        paths = (VISION_BACKEND, VISION_JOG, IK_CONFIG, SDK_BINARY)
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            return [f"视觉运行文件缺失: {path}" for path in missing]

        errors = []
        try:
            package_aid = python_constant(VISION_JOG, "EXPECTED_AID")
            expected_sdk = python_constant(VISION_JOG, "EXPECTED_SDK_SHA256")
            expected_ik = python_constant(VISION_BACKEND, "IK_SHA256")
        except Exception as exc:
            return [f"无法读取视觉包安全指纹: {exc}"]

        if package_aid != TARGET_ROBOT_AID:
            errors.append(
                "视觉包仍绑定其他机器人："
                f"package AID={package_aid or '未设置'}, target AID={TARGET_ROBOT_AID}；"
                "需建立77号机器人专用后端基线"
            )
        if not expected_sdk:
            errors.append("视觉包未声明EXPECTED_SDK_SHA256")
        elif sha256_file(SDK_BINARY) != expected_sdk:
            errors.append("视觉包要求的GDK SDK与本机实际文件不一致")
        if not expected_ik:
            errors.append("视觉包未声明IK_SHA256")
        else:
            actual_ik = sha256_file(IK_CONFIG)
            if actual_ik != expected_ik:
                errors.append(
                    "视觉包IK指纹与本机不一致："
                    f"package={expected_ik}, actual={actual_ik}；"
                    "禁止直接覆盖另一台机器人的全局IK配置"
                )
        return errors

    def _axis_map(self, delta, rotation):
        # 收敛判断必须使用视觉测得的原始残差，不能使用经增益/
        # 限幅后的本次指令量，否则会造成错误的“已收敛”判断。
        self._last_raw_norm_mm = math.sqrt(
            sum(float(delta[key]) ** 2 for key in ("x", "y", "z"))
        )
        values = [
            float(delta["x"]) * self.args.vision_gain,
            float(delta["y"]) * self.args.vision_gain,
            float(delta["z"]) * self.args.vision_gain,
        ]
        command_norm = math.sqrt(sum(v * v for v in values))
        if command_norm > self.args.vision_max_step_mm:
            scale = self.args.vision_max_step_mm / command_norm
            values = [v * scale for v in values]

        self._last_raw_rotation_deg = math.sqrt(
            sum(float(rotation[key]) ** 2 for key in ("x", "y", "z"))
        )
        rotation_values = [
            float(rotation[key]) * self.args.vision_rotation_gain
            for key in ("x", "y", "z")
        ]
        rotation_command_norm = math.sqrt(sum(v * v for v in rotation_values))
        if rotation_command_norm > self.args.vision_max_rot_step_deg:
            scale = self.args.vision_max_rot_step_deg / rotation_command_norm
            rotation_values = [v * scale for v in rotation_values]
        return {
            "rx": round(values[0], 3),
            "ry": round(values[1], 3),
            "rz": round(values[2], 3),
            "rrotvec_deg": [round(v, 4) for v in rotation_values],
        }

    @staticmethod
    def _load_helper():
        from vision_helper import get_pick_correction

        return get_pick_correction

    def warmup(self, dry_run=False):
        """在首个 WBC 前完成只读视觉 worker 初始化，避免姿态到位后再启动。"""
        if dry_run or self.args.vision_mode == "off":
            return
        try:
            from vision_helper import warm_vision_session
            started = time.monotonic()
            warm_vision_session()
            print(f"[视觉] 常驻worker预热完成，耗时 {time.monotonic() - started:.2f}s")
        except Exception as exc:
            # 与实际纠偏相同：worker不可用时不隐式降级为无视觉动作。
            raise StepFailed(f"视觉worker预热失败: {exc}")

    def wait_wbc_settled(self, action_name, dry_run=False):
        """在视觉采集前确认 WBC 关节已到示教目标，拒绝运动途中拍照。"""
        if dry_run or self.args.vision_mode == "off":
            return True
        try:
            from vision_helper import wait_for_wbc_settled
            return wait_for_wbc_settled(action_name) is not None
        except Exception as exc:
            raise StepFailed(f"WBC/{action_name} 到位确认异常: {exc}")

    @staticmethod
    def close():
        """释放仅属于本次总控的常驻视觉GDK worker。"""
        try:
            from vision_helper import close_vision_session
            close_vision_session()
        except Exception as exc:
            print(f"[vision] 关闭常驻worker失败: {exc}")

    def _failure(self, step_label, message):
        if self.args.vision_fallback == "fixed":
            print(f"[视觉][{step_label}] ⚠ {message}；按固定点位继续")
            return False
        raise StepFailed(f"{step_label}: {message}")

    def align_pick(self, g2, dry_run, reference, step_label):
        mode = self.args.vision_mode
        if mode == "off":
            print(f"[视觉][{step_label}] 已关闭，按固定点位继续")
            return True
        if dry_run:
            print(
                f"[视觉][{step_label}][DRY-RUN] reference={reference}, mode={mode}, "
                f"tolerance={self.args.vision_tol_mm}mm, "
                f"rotation_tolerance={self.args.vision_rot_tol_deg}deg, "
                f"max_step={self.args.vision_max_step_mm}mm, "
                f"max_rotation_step={self.args.vision_max_rot_step_deg}deg, "
                f"frames={self.args.vision_frames}, "
                f"max_iters={self.args.vision_max_iters}"
            )
            return True

        get_pick_correction = self._load_helper()
        if mode == "preview":
            result = get_pick_correction(axis_map=None, reference=reference)
            if result is None:
                return self._failure(step_label, "未取得有效视觉偏移")
            print(f"[视觉][{step_label}][预览] {result}，未下发动作")
            return True

        for iteration in range(self.args.vision_max_iters + 1):
            self._last_raw_norm_mm = None
            self._last_raw_rotation_deg = None
            measured_at = time.monotonic()
            offset = get_pick_correction(
                axis_map=self._axis_map,
                reference=reference,
                frame_count=self.args.vision_frames,
            )
            measurement_s = time.monotonic() - measured_at
            if offset is None:
                return self._failure(step_label, "未取得有效视觉偏移")
            if self._last_raw_norm_mm is None:
                return self._failure(step_label, "视觉未返回原始抓取残差")
            if self._last_raw_rotation_deg is None:
                return self._failure(step_label, "视觉未返回原始旋转残差")
            norm = self._last_raw_norm_mm
            rotation_norm = self._last_raw_rotation_deg
            print(
                f"[视觉][{step_label}] 第{iteration + 1}次测量: offset={offset}, "
                f"平移量={norm:.2f}mm, 旋转量={rotation_norm:.3f}deg, "
                f"测量耗时={measurement_s:.2f}s"
            )
            if (norm <= self.args.vision_tol_mm and
                    rotation_norm <= self.args.vision_rot_tol_deg):
                print(
                    f"[视觉][{step_label}] ✓ 右臂六维纠偏收敛，"
                    f"平移≤{self.args.vision_tol_mm:.2f}mm，"
                    f"旋转≤{self.args.vision_rot_tol_deg:.2f}deg"
                )
                return True
            if iteration >= self.args.vision_max_iters:
                return self._failure(step_label,
                    f"达到最大纠偏次数，残差仍为{norm:.2f}mm / "
                    f"{rotation_norm:.3f}deg"
                )
            moved_at = time.monotonic()
            if not g2.OFFSET(offset):
                return self._failure(step_label, "Minth.OFFSET执行失败或超时")
            print(f"[视觉][{step_label}] 第{iteration + 1}次运动耗时="
                  f"{time.monotonic()-moved_at:.2f}s")
            time.sleep(self.args.vision_settle_s)
        return self._failure(step_label, "视觉纠偏状态异常")


def setup_g2(timeout_s):
    runtime = "/data/wxf/wxf0721/runtime"
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    from minth import Minth

    return Minth.G2(timeout=timeout_s)


def required_wbc_actions(args):
    """返回本次流程必须存在的 WBC 动作名。

    standby 在流程中重复使用，但预检只检查一次。调试时如果跳过
    cam_check，则不强制要求对应动作存在。
    """
    actions = {
        args.wbc_standby,
        args.wbc_pre_pick,
        args.wbc_pick,
        args.wbc_lift,
        args.wbc_pre_place1,
        args.wbc_pre_place_lift,
        args.wbc_place,
    }
    if not args.skip_cam_check:
        actions.add(args.wbc_cam_check)
    return sorted(actions)


def wbc_resource_errors(args):
    """检查网页示教器保存在 robot_data.db 中的 WBC 动作。

    服务的 joints.py 实际从 SQLite 数据库读取，并不再依赖旧版
    datas/joints/WBC/*.json。本检查使用 SQLite URI 只读模式，不会改动
    示教数据。
    """
    db_path = Path(args.robot_db)
    if not db_path.is_file() or db_path.stat().st_size == 0:
        return [f"WBC数据库缺失或为空: {db_path}"]

    errors = []
    required = required_wbc_actions(args)
    try:
        connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        rows = connection.execute(
            "SELECT name, value FROM joints WHERE type = 'WBC'"
        ).fetchall()
        connection.close()
    except Exception as exc:
        return [f"无法读取WBC数据库 {db_path}: {exc}"]

    by_name = {name: value for name, value in rows}
    for name in required:
        raw_value = by_name.get(name)
        if raw_value is None:
            errors.append(f"尚未示教 WBC/{name}")
            continue
        try:
            value = json.loads(raw_value) if isinstance(raw_value, str) else raw_value
        except Exception as exc:
            errors.append(f"WBC/{name} 数据不是有效JSON: {exc}")
            continue
        if not isinstance(value, dict):
            errors.append(f"WBC/{name} 数据不是关节字典")
            continue
        missing = [key for key in WBC_JOINT_KEYS if key not in value]
        if missing:
            errors.append(
                f"WBC/{name} 缺少 {len(missing)} 个关节: {', '.join(missing)}"
            )
            continue
        invalid = []
        for key in WBC_JOINT_KEYS:
            joint_value = value[key]
            if (
                isinstance(joint_value, bool)
                or not isinstance(joint_value, (int, float))
                or not math.isfinite(float(joint_value))
            ):
                invalid.append(key)
        if invalid:
            errors.append(
                f"WBC/{name} 存在 {len(invalid)} 个非有限数值关节: "
                + ", ".join(invalid)
            )
    return errors


def minth_resource_errors():
    """只检查本机 Minth.G2 公开接口，不创建实例、不连接MQTT。"""
    runtime = "/data/wxf/wxf0721/runtime"
    if runtime not in sys.path:
        sys.path.insert(0, runtime)
    try:
        from minth import Minth
    except Exception as exc:
        return [f"无法导入Minth: {exc}"]
    required = ("WBC", "GO", "REL", "OFFSET", "GRIPPER", "TTS", "close")
    missing = [name for name in required if not callable(getattr(Minth.G2, name, None))]
    return [f"Minth.G2缺少必需接口: {', '.join(missing)}"] if missing else []


def argument_errors(args):
    """对会影响安全边界的参数做交叉校验。"""
    errors = []
    if args.dry_run and args.standalone:
        errors.append("--dry-run 与 --standalone 不能同时使用")
    if args.nav0 == args.nav1:
        errors.append("抓取与放置导航点相同，请核对 --nav0/--nav1")
    if not -180.0 <= args.rotate_deg <= 180.0:
        errors.append("底盘旋转角必须在[-180, 180]度内")
    if args.ee_descend_mm >= 0:
        errors.append("放货脱离动作 --ee-descend-mm 必须为负值（向下）")
    if abs(args.ee_descend_mm) > 50.0:
        errors.append("放货脱离动作绝对值不得超过50mm")
    if not 0.1 <= args.vision_tol_mm <= 10.0:
        errors.append("视觉收敛阈值必须在0.1至10mm之间")
    if not 0.1 <= args.vision_gain <= 1.5:
        errors.append("视觉增益必须在0.1至1.5之间")
    # 25mm 仅用于已验证的抓取工位；原始视觉残差仍由视觉worker的50mm
    # 拒绝线保护，服务端还会用实际末端反馈做位置/姿态到位校验。
    if args.vision_max_step_mm > 25.0:
        errors.append("单次视觉纠偏不得超过25mm")
    if not 1 <= args.vision_max_iters <= 8:
        errors.append("视觉纠偏次数必须在1至8之间")
    return errors


def preflight(args, plc_cfg=None):
    errors = argument_errors(args)
    # 放货阶段固定包含右末端下降，视觉 apply 也依赖 OFFSET。
    # 事故修复后 OFFSET 默认由服务端标志文件互锁；正式总控必须在
    # 启动前检查，避免流程运行到中途才被服务端拒绝。
    if not args.dry_run and not OFFSET_ENABLE_FILE.is_file():
        errors.append(
            f"OFFSET安全互锁未解除: 缺少 {OFFSET_ENABLE_FILE}；"
            "完成监督下小步XYZ验证前禁止正式运行"
        )
    if plc_cfg is None and not args.dry_run and not args.standalone:
        try:
            plc_cfg = load_plc_config(Path(args.plc_config))
        except Exception as exc:
            errors.append(f"PLC配置不可用: {exc}")
    errors.extend(wbc_resource_errors(args))
    errors.extend(minth_resource_errors())
    errors.extend(VisionAligner(args).resource_errors())
    if errors:
        print("[预检] 发现以下问题:")
        for item in errors:
            print(f"  - {item}")
        if not args.dry_run:
            raise PreflightError("正式运行预检失败")
    else:
        plc_check = "PLC已屏蔽" if args.standalone else "PLC配置"
        print(f"[预检] ✓ 参数、{plc_check}、Minth接口、WBC动作和视觉基线检查通过")
    return errors


class FlowRunner:
    def __init__(self, args, plc):
        self.args = args
        self.plc = plc
        self.g2 = None
        self.results = []
        self.started_at = time.time()
        self.vision = VisionAligner(args)

    def record(self, name, ok):
        self.results.append((name, bool(ok)))
        if not ok:
            raise StepFailed(name)
        self.plc.assert_healthy()

    def pause(self):
        if self.args.pause > 0 and not self.args.dry_run:
            time.sleep(self.args.pause)

    def speak(self, text):
        if not self.args.tts or self.args.dry_run:
            return
        try:
            if not self.g2.TTS(text):
                print(f"[TTS] 警告: 播报超时: {text}")
        except Exception as exc:
            print(f"[TTS] 警告: {exc}")

    def run_wbc(self, name, action_name):
        """执行网页示教器保存的具名 WBC 动作。

        这里统一经由 Minth.G2.WBC()，不再启动 execute/*.py 子进程。
        WBC 实际值由 services/joints.py 从 robot_data.db 的 joints/WBC
        记录读取，便于在网页中重新示教后直接生效。
        """
        self.run_g2(name, "WBC", action_name)

    def run_g2(self, name, method, *method_args):
        self.plc.assert_healthy()
        print(f"\n[{name}] {method}{method_args}")
        if self.args.dry_run:
            print(f"[{name}][DRY-RUN] 跳过")
            self.record(name, True)
            return
        try:
            ok = bool(getattr(self.g2, method)(*method_args))
        except Exception as exc:
            print(f"[{name}] 异常: {exc}")
            ok = False
        self.record(name, ok)
        self.pause()

    def print_summary(self):
        print("\n" + "=" * 60)
        if self.args.dry_run:
            print(
                f"DRY-RUN时序模拟（总耗时 {time.time() - self.started_at:.1f}s）："
                "下列✓仅表示调用链已遍历，不表示资源预检或实机动作通过"
            )
        else:
            print(f"执行结果（总耗时 {time.time() - self.started_at:.1f}s）")
        for name, ok in self.results:
            print(f"  {'✓' if ok else '✗'} {name}")
        print("=" * 60)

    def execute(self):
        # 阶段 A：首先确认 PLC 桥、S7 连接和 PLC 心跳全部正常。
        # 只有通信链路健康时才置 running=1，防止 PLC 误以为机器人已启动。
        self.plc.connect_until()
        self.plc.set_outputs(
            robot_auto_running=True,
            loading_pick_done=False,
            unloading_place_done=False,
        )
        if not self.args.dry_run:
            print("[机器人] 初始化 Minth.G2()...")
            self.g2 = setup_g2(self.args.robot_timeout_s)
            print("[机器人] ✓ Minth.G2() 已就绪")
            # 只读 GDK 启动可与随后张爪/WBC/导航并行，减少预抓取位后的空等。
            self.vision.warmup()
        self.speak("机器人已就绪，开始取放货流程")

        # 阶段 B：机器人到达上料位。PLC ready 放在导航完成之后等待，
        # 避免机器人还在路上时就把上料许可当作已消费。
        self.run_g2(
            "0.打开夹爪",
            "GRIPPER",
            {"left": base.LEFT_GRIPPER_OPEN_POS, "right": base.RIGHT_GRIPPER_OPEN_POS},
        )
        self.run_wbc("1.WBC待机", self.args.wbc_standby)
        self.run_g2("2.地图导航抓取点", "GO", self.args.nav0)

        self.speak("等待PLC上料允许信号")
        self.plc.wait_for_true(
            "loading_pick_ready", self.args.plc_poll_s, self.args.ready_wait_timeout_s
        )

        # 阶段 C：抓取。预抓取和抓取姿态后各做一次右臂视觉闭环。
        # 两阶段必须使用各自的参考，因为后续 WBC 会覆盖前一阶段的
        # 末端偏移。任一次纠偏失败默认抛出 StepFailed，不会闭爪。
        self.run_wbc("3.WBC预抓取姿态", self.args.wbc_pre_pick)
        if not self.vision.wait_wbc_settled(self.args.wbc_pre_pick, self.args.dry_run):
            raise StepFailed("3.WBC预抓取姿态未真实到位")
        pre_pick_vision_ok = self.vision.align_pick(
            self.g2,
            self.args.dry_run,
            reference=VISION_PRE_PICK_REFERENCE,
            step_label="3V.右臂预抓取视觉纠偏",
        )
        self.results.append(("3V.右臂预抓取视觉纠偏", bool(pre_pick_vision_ok)))
        self.plc.assert_healthy()
        self.run_wbc("4.WBC抓取姿态", self.args.wbc_pick)
        if not self.vision.wait_wbc_settled(self.args.wbc_pick, self.args.dry_run):
            raise StepFailed("4.WBC抓取姿态未真实到位")
        pick_vision_ok = self.vision.align_pick(
            self.g2,
            self.args.dry_run,
            reference=VISION_PICK_REFERENCE,
            step_label="4V.右臂抓取视觉纠偏",
        )
        self.results.append(("4V.右臂抓取视觉纠偏", bool(pick_vision_ok)))
        self.plc.assert_healthy()
        self.run_g2(
            "5.闭合夹爪",
            "GRIPPER",
            {"left": base.LEFT_GRIPPER_CLOSE_POS, "right": base.RIGHT_GRIPPER_CLOSE_POS},
        )
        self.run_wbc("6.WBC抬升姿态", self.args.wbc_lift)
        self.run_wbc("7.WBC待机姿态", self.args.wbc_standby)

        # 这里的“相机检测姿态”是原工艺的固定手臂姿态，不是本程序的
        # 抓取视觉纠偏点。--skip-cam-check 只用于调试，不改变 4V 抓取纠偏。
        if not self.args.skip_cam_check:
            self.run_wbc("8.WBC相机检测姿态", self.args.wbc_cam_check)
            self.run_wbc("9.WBC检测后待机", self.args.wbc_standby)
        self.run_g2("10.取货后退", "REL", {"x": -self.args.backward1_m})

        # done 采用脉冲而不是保持高电平，默认 2s 后由总控主动复位。
        self.plc.pulse_output("loading_pick_done", self.args.done_pulse_s)

        # 阶段 D：转场并等待下料许可。
        self.run_g2(
            "11.底盘旋转",
            "REL",
            {"yaw_rad": math.radians(self.args.rotate_deg)},
        )
        self.speak("等待PLC下料允许信号")
        self.plc.wait_for_true(
            "unloading_place_ready", self.args.plc_poll_s, self.args.ready_wait_timeout_s
        )
        self.run_g2("12.地图导航放置点", "GO", self.args.nav1)

        # 阶段 E：放置。这一段故意只调用已示教 WBC 和已知末端位移；
        # 不创建 VisionAligner，不读取视觉结果，也不用抓取偏差修改放置点。
        self.run_wbc("13.WBC预放置点1", self.args.wbc_pre_place1)
        self.run_wbc("14.WBC放货抬升姿态", self.args.wbc_pre_place_lift)
        # 现场工艺确认：抬升过渡姿态后直接进入最终放货姿态，
        # 不存在独立的“预放货”点位。
        self.run_wbc("15.WBC放货姿态", self.args.wbc_place)
        self.run_g2(
            "16.张开夹爪",
            "GRIPPER",
            {"left": base.LEFT_GRIPPER_OPEN_POS, "right": base.RIGHT_GRIPPER_OPEN_POS},
        )
        self.run_g2(
            "17.右末端下降",
            "OFFSET",
            {"rx": 0.0, "ry": 0.0, "rz": self.args.ee_descend_mm},
        )
        # 现场工艺调整：夹爪张开、右末端下降 30mm 后，不再让底盘
        # 微退 50mm。改为仅让右末端沿机器人 base 坐标系 X- 方向
        # 后退 100mm；OFFSET 后端会在运动期间持续保持左臂起始位姿。
        self.run_g2(
            "18.右末端沿base X-后退100mm",
            "OFFSET",
            {"rx": -100.0, "ry": 0.0, "rz": 0.0},
        )
        self.run_wbc("19.WBC待机", self.args.wbc_standby)
        self.run_g2("20.放货后退", "REL", {"x": -self.args.backward2_m})
        self.plc.pulse_output("unloading_place_done", self.args.done_pulse_s)

        # running 位不在此处单独清零，而是统一由 finally -> close() 清理。
        # 这样正常完成、中途异常和 Ctrl+C 都走同一条复位路径。
        self.speak("取放货流程完成")
        self.print_summary()

    def close(self):
        ok = True
        self.vision.close()
        if self.g2 is not None:
            try:
                self.g2.close()
            except Exception as exc:
                ok = False
                print(f"[机器人] 关闭Minth失败: {exc}")
        try:
            ok = bool(self.plc.close()) and ok
        except Exception as exc:
            ok = False
            print(f"[PLC] 清理异常: {exc}")
        return ok


def positive_float(value):
    number = float(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("必须大于0")
    return number


def nonnegative_float(value):
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("不能小于0")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plc-config", default=str(DEFAULT_PLC_CONFIG))
    parser.add_argument(
        "--standalone",
        action="store_true",
        help=(
            "实机独立空跑：不加载PLC配置、不连接PLC、不等待ready、"
            "不写running/done；机器人动作仍真实执行"
        ),
    )
    parser.add_argument(
        "--robot-db",
        default=str(DEFAULT_ROBOT_DB),
        help="网页示教器/WBC动作数据库",
    )
    parser.add_argument("--plc-startup-wait-s", type=nonnegative_float, default=30.0)
    parser.add_argument("--plc-ack-timeout-s", type=positive_float, default=5.0)
    parser.add_argument("--plc-poll-s", type=positive_float, default=0.2)
    parser.add_argument("--ready-wait-timeout-s", type=nonnegative_float, default=0.0)
    parser.add_argument("--done-pulse-s", type=positive_float, default=2.0)
    parser.add_argument("--robot-timeout-s", type=positive_float, default=60.0)
    parser.add_argument("--pause", type=nonnegative_float, default=base.DEFAULT_STEP_PAUSE)
    parser.add_argument("--nav0", type=int, default=base.DEFAULT_NAV_POINT_0)
    parser.add_argument("--nav1", type=int, default=base.DEFAULT_NAV_POINT_1)
    parser.add_argument("--backward1-m", type=positive_float, default=base.DEFAULT_BACKWARD1_M)
    parser.add_argument("--backward2-m", type=positive_float, default=base.DEFAULT_BACKWARD2_M)
    parser.add_argument("--rotate-deg", type=float, default=base.DEFAULT_ROTATE_DEG)
    parser.add_argument("--ee-descend-mm", type=float, default=base.DEFAULT_EE_DESCEND_MM)
    parser.add_argument("--skip-cam-check", action="store_true")
    parser.add_argument("--tts", action="store_true", help="启用流程语音提示")

    # WBC 动作名必须与网页示教器中保存的名称完全一致。
    # 下列参数让现场可在不修改源码的情况下更换动作名。
    parser.add_argument("--wbc-standby", default=DEFAULT_WBC_ACTIONS["standby"])
    parser.add_argument("--wbc-pre-pick", default=DEFAULT_WBC_ACTIONS["pre_pick"])
    parser.add_argument("--wbc-pick", default=DEFAULT_WBC_ACTIONS["pick"])
    parser.add_argument("--wbc-lift", default=DEFAULT_WBC_ACTIONS["lift"])
    parser.add_argument("--wbc-cam-check", default=DEFAULT_WBC_ACTIONS["cam_check"])
    parser.add_argument("--wbc-pre-place1", default=DEFAULT_WBC_ACTIONS["pre_place1"])
    parser.add_argument(
        "--wbc-pre-place-lift", default=DEFAULT_WBC_ACTIONS["pre_place_lift"]
    )
    parser.add_argument("--wbc-place", default=DEFAULT_WBC_ACTIONS["place"])

    parser.add_argument(
        "--vision-mode",
        choices=("off", "preview", "apply"),
        default="apply",
        help="off=关闭，preview=两阶段只测量，apply=预抓取和抓取后右臂闭环下发；默认apply",
    )
    parser.add_argument(
        "--vision-fallback",
        choices=("abort", "fixed"),
        default="abort",
        help="视觉失败时终止或回退固定点位；默认终止",
    )
    parser.add_argument("--vision-gain", type=positive_float, default=1.0)
    parser.add_argument("--vision-rotation-gain", type=positive_float, default=1.0)
    parser.add_argument("--vision-tol-mm", type=positive_float, default=3.0)
    parser.add_argument("--vision-rot-tol-deg", type=positive_float, default=0.5)
    parser.add_argument("--vision-max-step-mm", type=positive_float, default=25.0)
    parser.add_argument("--vision-max-rot-step-deg", type=positive_float, default=1.0)
    parser.add_argument("--vision-max-iters", type=int, default=4)
    parser.add_argument("--vision-frames", type=int, default=5,
                        help="每轮纠偏的有效视觉帧数（3~20；默认5）")
    parser.add_argument("--vision-settle-s", type=nonnegative_float, default=0.2)
    parser.add_argument(
        "--confirm-right-arm-axis-map",
        action="store_true",
        help="兼容旧命令；本机坐标映射已从offset_move_common.py确认",
    )
    teach_group = parser.add_mutually_exclusive_group()
    teach_group.add_argument(
        "--teach-pre-pick-reference",
        action="store_true",
        help="仅执行当前开机的预抓取视觉参考示教，然后退出",
    )
    teach_group.add_argument(
        "--teach-pick-reference",
        action="store_true",
        help="仅执行当前开机的抓取视觉参考示教，然后退出",
    )
    parser.add_argument(
        "--confirm-teach-pose",
        action="store_true",
        help="确认当前已在所选阶段的标准姿态，工装和标定板未动；仅与参考示教选项同用",
    )
    parser.add_argument(
        "--check-plc-health",
        action="store_true",
        help="只读连接PLC常驻服务，确认S7/心跳/信号后退出，不改写流程位",
    )
    parser.add_argument("--preflight", action="store_true", help="仅做正式运行资源预检")
    parser.add_argument("--dry-run", action="store_true", help="不连接PLC/机器人，仅打印流程")
    return parser


def print_plan(args):
    print("=" * 60)
    print("PLC联动取放货 + 右臂视觉纠偏")
    print(f"Dry Run: {args.dry_run}")
    print(f"导航点: 抓取={args.nav0}, 放置={args.nav1}")
    print(
        f"视觉: mode={args.vision_mode}, fallback={args.vision_fallback}, "
        f"tol={args.vision_tol_mm}mm, max_step={args.vision_max_step_mm}mm, "
        f"rot_tol={args.vision_rot_tol_deg}deg, "
        f"max_rot_step={args.vision_max_rot_step_deg}deg, "
        f"frames={args.vision_frames}, settle={args.vision_settle_s}s, "
        f"max_iters={args.vision_max_iters}"
    )
    print(
        f"视觉参考: pre_pick={VISION_PRE_PICK_REFERENCE}, "
        f"pick={VISION_PICK_REFERENCE}"
    )
    print(
        "WBC: "
        f"standby={args.wbc_standby}, pre_pick={args.wbc_pre_pick}, "
        f"pick={args.wbc_pick}, lift={args.wbc_lift}, "
        f"cam_check={args.wbc_cam_check}, pre_place1={args.wbc_pre_place1}, "
        f"pre_place_lift={args.wbc_pre_place_lift}, place={args.wbc_place}"
    )
    if args.standalone:
        print("PLC: STANDALONE，本次不连接、不读取、不写入任何PLC信号")
    else:
        print("PLC: MQTT桥统一读写，常驻服务独占Snap7和DBX0.0心跳")
    print("=" * 60)


def run_teach(args, reference, label):
    if not VISION_HELPER.is_file() or not VISION_PACKAGE.is_dir():
        raise PreflightError(
            f"无法示教：需先安装视觉包 {VISION_PACKAGE} 并保留 {VISION_HELPER}"
        )
    if not args.confirm_teach_pose:
        raise PreflightError(
            f"示教会覆盖{reference.name}；确认本机已处于标准{label}姿态后，"
            "显式加 --confirm-teach-pose"
        )
    runtime_errors = VisionAligner._runtime_fingerprint_errors()
    if runtime_errors:
        raise PreflightError("；".join(runtime_errors))
    from vision_helper import teach_pick_reference

    return 0 if teach_pick_reference(reference=reference, label=label) else 1


def run_plc_health_check(args):
    """无机器人动作、无PLC位写入的链路检查。"""
    try:
        cfg = load_plc_config(Path(args.plc_config))
        plc = MqttPlcController(
            cfg,
            startup_wait_s=args.plc_startup_wait_s,
            ack_timeout_s=args.plc_ack_timeout_s,
        )
        plc.connect_until()
        snapshot = plc.health_snapshot()
        print("[PLC][只读检查] " + json.dumps(snapshot, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"[PLC][只读检查失败] {exc}")
        return 2
    finally:
        if "plc" in locals():
            plc.close(clear_outputs=False)


def main():
    args = build_parser().parse_args()
    if args.vision_max_iters < 1:
        raise SystemExit("--vision-max-iters 必须至少为1")
    if not 3 <= args.vision_frames <= 20:
        raise SystemExit("--vision-frames 必须为3~20")
    if args.teach_pre_pick_reference or args.teach_pick_reference:
        try:
            if args.teach_pre_pick_reference:
                return run_teach(args, VISION_PRE_PICK_REFERENCE, "预抓取")
            return run_teach(args, VISION_PICK_REFERENCE, "抓取")
        except PreflightError as exc:
            print(f"[预检失败] {exc}")
            return 5
    if args.check_plc_health:
        return run_plc_health_check(args)

    print_plan(args)
    plc_cfg = None
    try:
        if not args.dry_run and not args.standalone:
            plc_cfg = load_plc_config(Path(args.plc_config))
        preflight(args, plc_cfg)
    except PreflightError as exc:
        print(f"[预检失败] {exc}")
        return 5
    if args.preflight:
        return 0

    run_lock = ProcessLock()
    if not args.dry_run:
        try:
            run_lock.acquire()
        except PreflightError as exc:
            print(f"[预检失败] {exc}")
            return 5

    if args.dry_run:
        plc = DryRunPlcController()
    elif args.standalone:
        plc = StandalonePlcController()
    else:
        plc = MqttPlcController(
            plc_cfg,
            startup_wait_s=args.plc_startup_wait_s,
            ack_timeout_s=args.plc_ack_timeout_s,
        )
    runner = FlowRunner(args, plc)
    exit_code = 0
    try:
        runner.execute()
    except StepFailed as exc:
        print(f"[失败] 动作/视觉步骤失败: {exc}")
        runner.print_summary()
        exit_code = 1
    except PlcCommunicationError as exc:
        print(f"[失败] PLC通信失败: {exc}")
        runner.print_summary()
        exit_code = 2
    except KeyboardInterrupt:
        print("[中断] 用户中止，正在清除PLC流程位")
        exit_code = 130
    except Exception as exc:
        print(f"[异常] {exc}")
        traceback.print_exc()
        exit_code = 3
    finally:
        if not runner.close() and exit_code == 0:
            exit_code = 4
        run_lock.release()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
