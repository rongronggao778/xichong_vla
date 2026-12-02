#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minth 机器人控制类库

通过 MQTT 向 g2_minth_app_service 发送命令，并同步等待执行完成。

用法：
    from minth import Minth

    robot = Minth.G2()
    robot.GO(9)                 # 导航到地图点位 9
    robot.WBC("hold")           # 执行全身关节动作 hold.json
    robot.ARMS("hold")          # 执行双臂关节动作 arms/hold.json
    robot.TTS("你好")           # 语音播报
    robot.REL({"x": 0.3})       # 底盘前进 0.3 米
    robot.OFFSET({"lx": 20})    # 左末端相对移动 20mm
    robot.GRIPPER({"left": 0.5, "right": 0.5})
    robot.YOLO("7.14.pt")       # YOLO 目标检测
    robot.YOLO("wxf.pt")        # 使用 wxf.pt 模型检测
    robot.CHASSIS_CORRECT()     # 根据 detect.json 纠正底盘水平偏移
    robot.JOINT("idx11_head_joint1", offset=0.01)   # 单关节增量微调
    robot.JOINT("idx11_head_joint1", value=0.0)     # 单关节运动到指定角度
    robot.WAIST_CORRECT()       # 根据 detect.json 的 angle_rad 纠正腰部旋转
    robot.close()

    # X2 型号（预留）
    # x2 = Minth.X2()
"""

import json
import os
import threading
import time
import uuid

import paho.mqtt.client as mqtt


# ── MQTT 配置（与 services/main.py 对齐）─────────────────
MQTT_BROKER = "localhost"
MQTT_PORT = 1883
# 关节运动命令主题
JOINTS_TOPIC = "/humanoid/joints/control"
# 动作命令主题
COMMANDS_TOPIC = "/humanoid/commands/data"
# 命令完成通知主题
DONE_TOPIC = "/humanoid/commands/done"
# 相机控制主题
CAMERA_TOPIC = "/humanoid/camera/control"
# S7 synch 数据主题
DATA_READ_TOPIC = "/humanoid/data/read"
DATA_WRITE_TOPIC = "/humanoid/data/write"
DATA_RESPONSE_TOPIC = "/humanoid/data/response"

# 默认超时时间（秒）
DEFAULT_TIMEOUT = 15
# 首次 Ctrl+C 先等待服务端当前动作收尾，避免客户端退出后动作服务仍占用控制器。
# 等待期间再次 Ctrl+C 仍可强制退出。
INTERRUPT_DRAIN_TIMEOUT = 75.0

# detect.json 路径（runtime/../detect/detect.json）
_DETECT_JSON = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "detect", "detect.json",
)

# 像素 → 米 转换系数
# 实测：70 像素偏移 → 需向右移动 130 毫米 → 系数 = 130/70/1000 m/px
# 向右 = y 负方向，故加负号
PX_TO_METER = -130.0 / 70.0 / 1000.0


# ── GDK 底盘电源状态 (DDS 通道, 只读, 与 MQTT 无关) ─────────────
# agibot_gdk 依赖 env.sh 的 LD_LIBRARY_PATH, glibc 在进程启动时固化搜索路径,
# 运行中改 os.environ / ctypes 预加载都不可靠 (实测 libaorta 预加载会段错误),
# 故用子进程: source env.sh 后跑 gdk_power_helper.py 输出 JSON, 主进程解析。
_GDK_POWER_HELPER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "gdk_power_helper.py")


def _read_chassis_power_via_gdk(timeout=25.0):
    """子进程调用 GDK 读底盘电源状态, 返回 dict; 失败返回 None。"""
    if not os.path.exists(_GDK_POWER_HELPER):
        print(f"[Minth] GDK helper 不存在: {_GDK_POWER_HELPER}")
        return None
    import subprocess
    try:
        proc = subprocess.run(
            ["/bin/bash", "-c",
             'source /home/agi/app/env.sh >/dev/null 2>&1; '
             f'exec timeout 20 python3 "{_GDK_POWER_HELPER}"'],
            capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print("[Minth] GDK 电源状态读取超时")
        return None
    except Exception as exc:
        print(f"[Minth] GDK 电源状态读取失败: {exc}")
        return None
    # helper 的 stdout 最后一行是 JSON (前面可能有 glog/DDS 初始化输出)
    for line in reversed((proc.stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    print(f"[Minth] GDK helper 无有效输出 (rc={proc.returncode})")
    return None


class _RobotBase:
    """机器人基类：封装 MQTT 通信和同步等待逻辑"""

    def __init__(self, broker=MQTT_BROKER, port=MQTT_PORT, timeout=DEFAULT_TIMEOUT, client_id=None):
        self.broker = broker
        self.port = port
        self.timeout = timeout
        self._done_event = threading.Event()
        self._done_success = True
        self._done_error = ""
        self._pending_cmd = None
        self._motion_request_id = None
        self._connected = False
        self._data_lock = threading.Lock()
        self._data_ready = threading.Event()
        self._data_request_id = None
        self._data_response = None
        cid = client_id or f"minth_{self.__class__.__name__}_{id(self)}"
        self._client = mqtt.Client(
            mqtt.CallbackAPIVersion.VERSION2,
            client_id=cid,
        )
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message
        self._client.connect(broker, port)
        self._client.loop_start()
        # 等待连接建立
        for _ in range(50):
            if self._connected:
                break
            threading.Event().wait(0.1)
        if not self._connected:
            raise ConnectionError(f"无法连接到 MQTT broker {broker}:{port}")

    # ── MQTT 回调 ──────────────────────────────────────────
    def _on_connect(self, client, userdata, flags, rc, properties=None):
        if rc == 0:
            client.subscribe(DONE_TOPIC, qos=2)
            client.subscribe(DATA_RESPONSE_TOPIC, qos=0)
            self._connected = True
        else:
            raise ConnectionError(f"MQTT 连接失败，返回码: {rc}")

    def _on_message(self, client, userdata, msg):
        if msg.topic == DONE_TOPIC:
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
            except Exception:
                payload = {}
            # 同名命令、其他客户端或超时请求的回执不得唤醒当前动作。
            if (self._motion_request_id is None or
                    payload.get("request_id") != self._motion_request_id):
                return
            reply_cmd = payload.get("cmd")
            if self._pending_cmd and reply_cmd and reply_cmd != self._pending_cmd:
                return
            self._done_success = bool(payload.get("success", True))
            self._done_error = str(payload.get("error") or "")
            self._done_event.set()

        elif msg.topic == DATA_RESPONSE_TOPIC:
            try:
                payload = json.loads(msg.payload.decode("utf-8"))
            except Exception:
                return
            if payload.get("request_id") == self._data_request_id:
                self._data_response = payload
                self._data_ready.set()

    # ── 核心：发送命令并等待完成 ────────────────────────────
    # 关节命令集合（发送到 /humanoid/joints/control）
    _JOINT_CMDS = {"WBC", "arms", "left", "right", "head", "waist", "joint"}

    def _send_and_wait(self, cmd, data=None):
        """发送命令并等待 DONE_TOPIC 回复或超时

        关节命令发送到 /humanoid/joints/control，
        动作命令发送到 /humanoid/commands/data。
        """
        self._motion_request_id = uuid.uuid4().hex
        payload = {"command": cmd, "request_id": self._motion_request_id}
        if data is not None:
            payload["data"] = data

        # 选择目标主题
        topic = JOINTS_TOPIC if cmd in self._JOINT_CMDS else COMMANDS_TOPIC

        self._pending_cmd = cmd
        self._done_success = True
        self._done_error = ""
        self._done_event.clear()
        msg_str = json.dumps(payload, ensure_ascii=False)
        self._client.publish(topic, msg_str, qos=2)
        print(f"[Minth] → {cmd}: {data}")

        interrupted = False
        try:
            try:
                done = self._done_event.wait(timeout=self.timeout)
            except KeyboardInterrupt:
                interrupted = True
                print(
                    "[Minth] 收到 Ctrl+C，等待当前 %s 在服务端安全收尾；"
                    "再次 Ctrl+C 可强制退出" % cmd
                )
                done = self._done_event.wait(timeout=INTERRUPT_DRAIN_TIMEOUT)

            success = done and self._done_success
            if success:
                print(f"[Minth] ✓ {cmd} 执行完成")
            elif done:
                print(f"[Minth] ✗ {cmd} 执行失败: {self._done_error or '服务端拒绝'}")
            else:
                waited = INTERRUPT_DRAIN_TIMEOUT if interrupted else self.timeout
                print(f"[Minth] ✗ {cmd} 超时 ({waited:g}s)")
        finally:
            self._pending_cmd = None
            self._motion_request_id = None
        if interrupted:
            raise KeyboardInterrupt
        return success

    # ── 释放资源 ──────────────────────────────────────────
    def close(self):
        if self._client:
            self._client.loop_stop()
            self._client.disconnect()
            self._client = None

    def __del__(self):
        self.close()


class G2(_RobotBase):
    """Minth G2 机器人控制类

    所有方法均为同步阻塞调用：发送 MQTT 命令后等待 /G2_minth_app_done 回复，
    收到后返回 True；15 秒超时返回 False。
    """

    def readData(self, name):
        """读取 S7 synch read 变量，返回当前缓存值或 None。"""
        with self._data_lock:
            request_id = uuid.uuid4().hex
            payload = {"command": "read", "name": name, "request_id": request_id}
            self._data_request_id = request_id
            self._data_response = None
            self._data_ready.clear()
            message_json = json.dumps(payload, ensure_ascii=False)
            print(f"[Minth] MQTT {DATA_READ_TOPIC}: {message_json}")
            info = self._client.publish(DATA_READ_TOPIC, message_json, qos=0)
            if getattr(info, "rc", mqtt.MQTT_ERR_SUCCESS) != mqtt.MQTT_ERR_SUCCESS:
                return None
            if not self._data_ready.wait(timeout=self.timeout):
                print(f"[Minth] readData({name}) 超时")
                return None
            response = self._data_response or {}
            value = response.get("value") if response.get("command") == "read" else None
            print(f"[Minth] readData({name}) = {value}")
            return value

    def waitData(self, name, value, timeout=None, poll_interval=0.5):
        """等待 S7 read 变量等于指定值。

        默认持续等待；timeout 为秒，超时返回 False，匹配返回 True。
        readData 返回 None 表示未取得有效值，不作为匹配结果。
        """
        if not isinstance(name, str) or not name:
            raise ValueError("waitData 的 name 必须是非空字符串")
        if timeout is not None and timeout < 0:
            raise ValueError("waitData 的 timeout 不能为负数")
        if poll_interval <= 0:
            raise ValueError("waitData 的 poll_interval 必须大于零")

        deadline = None if timeout is None else time.monotonic() + timeout
        print(f"[Minth] 等待 {name}={value!r}" +
              ("（不设超时）" if deadline is None else f"（超时 {timeout}s）"))
        while True:
            current = self.readData(name)
            if current is not None and current == value:
                print(f"[Minth] ✓ {name}={value!r}")
                return True
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    print(f"[Minth] ✗ 等待 {name}={value!r} 超时，当前值={current!r}")
                    return False
                time.sleep(min(poll_interval, remaining))
            else:
                time.sleep(poll_interval)

    def CHASSIS_POWER(self):
        """读取底盘电源状态 (GDK 只读接口, 不动机器人)。

        返回 dict:
            battery_soc / battery_voltage: 每块电池的电量(%) / 输出电压(V) 列表
            charge_plug_insert: 充电插头插入状态
            estop / estop_fault: 急停踏板状态 / 故障状态
            board_fault / board_temp: 电源板故障位 / 温度(C)
            motor_power: [左牵引, 右牵引, 左转向, 右转向] 电源状态
        GDK 不可用或读取失败返回 None。
        """
        return _read_chassis_power_via_gdk()

    def setData(self, name, value):
        """设置 S7 synch write 变量，返回服务端是否接受。"""
        with self._data_lock:
            request_id = uuid.uuid4().hex
            payload = {
                "command": "write",
                "name": name,
                "value": value,
                "request_id": request_id,
            }
            self._data_request_id = request_id
            self._data_response = None
            self._data_ready.clear()
            message_json = json.dumps(payload, ensure_ascii=False)
            print(f"[Minth] MQTT {DATA_WRITE_TOPIC}: {message_json}")
            info = self._client.publish(DATA_WRITE_TOPIC, message_json, qos=0)
            if getattr(info, "rc", mqtt.MQTT_ERR_SUCCESS) != mqtt.MQTT_ERR_SUCCESS:
                return False
            if not self._data_ready.wait(timeout=self.timeout):
                print(f"[Minth] setData({name}, {value}) 超时")
                return False
            response = self._data_response or {}
            accepted = (
                response.get("command") == "write" and
                response.get("success") is True
            )
            print(
                f"[Minth] setData({name}, {value}): "
                f"{'已接收' if accepted else '被拒绝'}"
            )
            return accepted

    def GO(self, num):
        """导航到指定地图点位
        Args:
            num: 导航点索引（整数），如 9
        Returns:
            bool: True=执行完成，False=超时
        """
        return self._send_and_wait("go", num)

    def WBC(self, name):
        """全身关节运动
        Args:
            name: 动作名称字符串，对应 datas/joints/WBC/{name}.json
                  例如 "hold"
        Returns:
            bool
        """
        return self._send_and_wait("WBC", name)

    def ARMS(self, name):
        """双臂关节运动
        Args:
            name: 动作名称字符串，对应 datas/joints/arms/{name}.json
                  例如 "hold"
        Returns:
            bool
        """
        return self._send_and_wait("arms", name)

    def OFFSET(self, data):
        """末端执行器相对移动
        Args:
            data: dict，单位毫米，如 {"lx": 20, "ly": 0, "lz": 0,
                  "rx": 0, "ry": 0, "rz": 0}。可选字段
                  ``lrotvec_deg`` / ``rrotvec_deg`` 是 base 固定坐标系下
                  的三维旋转向量（度）；省略时保持原姿态。
        Returns:
            bool
        """
        return self._send_and_wait("offset_move", data)

    def REL(self, data):
        """底盘相对运动
        Args:
            data: dict，单位米，如 {"x": 0.3, "y": 0, "yaw_rad": 0}
                  x: 前进(+)/后退(-)
                  y: 左(+)/右(-)
                  yaw_rad: 左转(+)/右转(-)
        Returns:
            bool
        """
        return self._send_and_wait("go_rel", data)

    def RESTORE_CONTROL_MODE(self):
        """将控制器恢复到示教可用的位置模式 1。"""
        return self._send_and_wait("restore_control_mode")

    def TTS(self, text):
        """语音播报
        Args:
            text: 要播报的文本字符串
        Returns:
            bool
        """
        return self._send_and_wait("tts", text)

    def GRIPPER(self, data):
        """夹爪控制
        Args:
            data: dict，如 {"left": 0.5, "right": 0.5}
                  负值=张开，正值=闭合
        Returns:
            bool
        """
        return self._send_and_wait("grab", data)

    def YOLO(self, model="wxf.pt"):
        """YOLO 目标检测

        拍摄头部彩色+深度图，发送给 YOLO 服务进行检测，等待完成后返回。

        通过 MQTT 向 /humanoid/camera/control 发送 {"command":"detect","yolo":"<model>"}，
        camera.py 执行完毕后会向 /humanoid/commands/done 发送 {"command":"done"}。

        Args:
            model: YOLO 模型文件名，如 "wxf.pt"、"7.14.pt"
        Returns:
            bool: True=检测完成，False=超时
        """
        payload = {"command": "detect", "yolo": model}
        self._done_event.clear()
        msg_str = json.dumps(payload, ensure_ascii=False)
        self._client.publish(CAMERA_TOPIC, msg_str, qos=2)
        print(f"[Minth] → YOLO: model={model}")

        # YOLO 检测耗时较长，使用较长超时
        done = self._done_event.wait(timeout=120)
        if done:
            print(f"[Minth] ✓ YOLO 检测完成")
        else:
            print(f"[Minth] ✗ YOLO 超时 (120s)")
        return done

    def CHASSIS_CORRECT(self, detect_json=None, px_to_meter=None):
        """底盘水平偏移纠正

        读取 detect/detect.json 中的 horizontal_offset_px 像素值，
        按转换系数换算为米，执行底盘 Y 方向相对移动。

        转换关系：70 像素 → 向右 130 毫米
        即 1 像素 → 130/70/1000 ≈ 0.001857 米
        向右为 y 负方向，故 y_meters = -px * 130/75/1000

        Args:
            detect_json: 可选，自定义 detect.json 路径；默认使用 ../detect/detect.json
            px_to_meter: 可选，自定义像素到米的转换系数；默认使用 PX_TO_METER
        Returns:
            bool: True=纠正完成，False=超时或无数据
        """
        path = detect_json or _DETECT_JSON
        if not os.path.isfile(path):
            print(f"[Minth] ✗ CHASSIS_CORRECT: 检测结果文件不存在: {path}")
            return False

        try:
            with open(path, "r", encoding="utf-8") as f:
                result = json.load(f)
        except Exception as e:
            print(f"[Minth] ✗ CHASSIS_CORRECT: 读取 JSON 失败: {e}")
            return False

        px = result.get("horizontal_offset_px")
        if px is None:
            print(f"[Minth] ✗ CHASSIS_CORRECT: 结果中无 horizontal_offset_px 字段")
            return False

        try:
            px = float(px)
        except (TypeError, ValueError):
            print(f"[Minth] ✗ CHASSIS_CORRECT: horizontal_offset_px 不是数值: {px}")
            return False

        coef = px_to_meter if px_to_meter is not None else PX_TO_METER
        y_meters = px * coef
        print(f"[Minth] CHASSIS_CORRECT: offset_px={px:.1f}, y_meters={y_meters:.4f}")

        return self._send_and_wait("go_rel", {"x": 0, "y": y_meters, "yaw_rad": 0})

    def JOINT(self, name, offset=None, value=None):
        """单关节控制

        通过 MQTT 向 /humanoid/joints/control 发送 joint 命令，可增量微调或运动到指定角度。

        Args:
            name: 关节名，如 "idx11_head_joint1"、"idx01_body_joint1"
            offset: 增量微调值（弧度），如 0.01
            value: 目标角度（弧度），如 0.0
            注意：offset 和 value 二选一，若都提供则使用 value
        Returns:
            bool: True=执行完成，False=超时
        """
        if value is None and offset is None:
            print("[Minth] ✗ JOINT: 需要提供 offset 或 value 参数")
            return False

        data = {"name": name}
        if value is not None:
            data["value"] = value
            print(f"[Minth] → JOINT: {name} value={value}")
        else:
            data["offset"] = offset
            print(f"[Minth] → JOINT: {name} offset={offset}")

        return self._send_and_wait("joint", data)

    def WAIST_CORRECT(self, detect_json=None, joint_name="idx05_body_joint5"):
        """腰部旋转纠正

        读取 detect/detect.json 中的 angle_rad 弧度值，
        执行腰部关节旋转到该角度。

        Args:
            detect_json: 可选，自定义 detect.json 路径；默认使用 ../detect/detect.json
            joint_name: 腰部旋转关节名，默认 "idx05_body_joint5"
        Returns:
            bool: True=旋转完成，False=超时或无数据
        """
        path = detect_json or _DETECT_JSON
        if not os.path.isfile(path):
            print(f"[Minth] ✗ WAIST_CORRECT: 检测结果文件不存在: {path}")
            return False

        try:
            with open(path, "r", encoding="utf-8") as f:
                result = json.load(f)
        except Exception as e:
            print(f"[Minth] ✗ WAIST_CORRECT: 读取 JSON 失败: {e}")
            return False

        angle = result.get("angle_rad")*(-1)
        if angle is None:
            print(f"[Minth] ✗ WAIST_CORRECT: 结果中无 angle_rad 字段")
            return False

        try:
            angle = float(angle)
        except (TypeError, ValueError):
            print(f"[Minth] ✗ WAIST_CORRECT: angle_rad 不是数值: {angle}")
            return False

        print(f"[Minth] WAIST_CORRECT: {joint_name} angle_rad={angle:.4f}")
        return self.JOINT(joint_name, offset=angle)


class X2(_RobotBase):
    """Minth X2 机器人控制类（预留）

    后续实现时，在此添加 X2 专属方法。
    """
    pass


class Minth:
    """Minth 机器人命名空间

    用法：
        robot = Minth.G2()
        robot.GO(9)

        # X2（预留）
        # robot = Minth.X2()
    """
    G2 = G2
    X2 = X2
