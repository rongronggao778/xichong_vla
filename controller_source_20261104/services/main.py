#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
main.py — Humanoid 机器人控制服务（单一入口）

本文件是整个机器人控制服务的唯一入口，启动后会：
  1. 初始化 GDK（创建 Robot / Camera / Slam / Lidar 等全局对象）
  2. 连接 MQTT broker
  3. 订阅所有控制主题
  4. 启动相机流发布线程和状态发布线程
  5. 进入 MQTT 消息循环，分发命令到各组件

组件模块（均由 main.py 导入并调度）：
  - common.py     共享基础设施（GDK 初始化、MQTT 客户端、状态管理）
  - camera.py     相机数据发布与控制（/humanoid/camera/）
  - joints.py     关节运动控制与数据持久化（/humanoid/joints/）
  - status.py     机器人状态与点云发布（/humanoid/status/）
  - commands.py   动作命令处理（tts/grab/go 等，/humanoid/commands/）
  - map.py        地图点位管理（/humanoid/map/）
  - programs.py   runtime 程序调试（/humanoid/programs/）

MQTT 主题结构（遵循 SKILL.md 规则）：
  /humanoid/camera/data         服务端发布相机帧
  /humanoid/camera/control      客户端控制相机（start/stop/save_photo/detect）
  /humanoid/joints/data         服务端发布关节数据列表
  /humanoid/joints/control      客户端控制关节运动（WBC/arms/head/...）
  /humanoid/joints/save         客户端保存关节/位姿数据
  /humanoid/status/data         服务端发布机器人状态
  /humanoid/status/control      客户端控制状态/点云
  /humanoid/status/cloud        服务端发布点云
  /humanoid/commands/data       客户端发送动作命令（tts/grab/go/...）
  /humanoid/commands/done       服务端发布完成通知
  /humanoid/map/points          服务端发布地图点位
  /humanoid/map/control         客户端控制地图点位
  /humanoid/programs/control    客户端控制程序调试
  /humanoid/programs/step       服务端发布执行步骤
  /humanoid/programs/codes      服务端发布代码内容
  /humanoid/programs/files      服务端发布文件列表
"""

import os
import sys
import json
import threading

# 确保能导入同目录下的组件模块
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import common
import data as db
import camera
import joints
import status
import commands
import map as map_module
import programs
import modbus
import s7


# ═══════════════════════════════════════════════════════════
#  MQTT 回调
# ═══════════════════════════════════════════════════════════

def on_connect(client, userdata, flags, rc, properties=None):
    """连接成功后订阅所有控制主题"""
    if rc == 0:
        print(f"\n[MQTT] 已连接到 {common.MQTT_BROKER}:{common.MQTT_PORT}")
        # 订阅所有控制主题
        client.subscribe(common.TOPIC_CAMERA_CONTROL, qos=0)
        client.subscribe(common.TOPIC_JOINTS_CONTROL, qos=2)
        client.subscribe(common.TOPIC_JOINTS_SAVE, qos=0)
        client.subscribe(common.TOPIC_STATUS_CONTROL, qos=0)
        client.subscribe(common.TOPIC_COMMANDS_DATA, qos=2)
        client.subscribe(common.TOPIC_MAP_CONTROL, qos=0)
        client.subscribe(common.TOPIC_PROGRAMS_CONTROL, qos=0)
        client.subscribe(common.TOPIC_MODBUS_CONTROL, qos=0)
        client.subscribe(common.TOPIC_DATA_READ, qos=0)
        client.subscribe(common.TOPIC_DATA_WRITE, qos=0)
        print("[MQTT] 已订阅所有控制主题:")
        print(f"  - {common.TOPIC_CAMERA_CONTROL}")
        print(f"  - {common.TOPIC_JOINTS_CONTROL}")
        print(f"  - {common.TOPIC_JOINTS_SAVE}")
        print(f"  - {common.TOPIC_STATUS_CONTROL}")
        print(f"  - {common.TOPIC_COMMANDS_DATA}")
        print(f"  - {common.TOPIC_MAP_CONTROL}")
        print(f"  - {common.TOPIC_PROGRAMS_CONTROL}")
        print(f"  - {common.TOPIC_MODBUS_CONTROL}")
        print(f"  - {common.TOPIC_DATA_READ}")
        print(f"  - {common.TOPIC_DATA_WRITE}")
        print("-" * 60)
    else:
        print(f"[MQTT] 连接失败，返回码: {rc}")


# MQTT 网络线程不得执行阻塞运动，否则 keepalive、状态发送都会被拖死。
# 不排队：忙时立即拒绝，避免客户端超时/退出后积压的运动稍后自动执行。
_motion_dispatch_lock = threading.Lock()


def _run_motion_request(topic, payload):
    success, error = False, "命令未完成"
    try:
        success, error = _dispatch_payload(topic, payload)
    except Exception as exc:
        error = str(exc)
        print(f"[命令] 工作线程异常: {exc}")
    finally:
        _motion_dispatch_lock.release()
    # 先释放调度锁，再发送唯一回执，顺序 SDK 才能立即提交下一步。
    common.publish_done(payload.get("command"), success=success, error=error,
                        request_id=payload.get("request_id"))


def on_message(client, userdata, msg):
    """收到 MQTT 消息时按主题分发到对应组件"""
    try:
        payload = json.loads(msg.payload.decode("utf-8"))
    except Exception as e:
        print(f"[MQTT] 解析失败: {e}，原始: {msg.payload}")
        return

    topic = msg.topic
    if not isinstance(payload, dict):
        print(f"[MQTT] 拒绝非对象消息: {topic}")
        return
    if topic in (common.TOPIC_JOINTS_CONTROL, common.TOPIC_COMMANDS_DATA):
        if getattr(msg, "retain", False):
            common.publish_done(payload.get("command"), success=False,
                                error="拒绝保留的历史运动命令",
                                request_id=payload.get("request_id"))
            return
        if not _motion_dispatch_lock.acquire(blocking=False):
            common.publish_done(payload.get("command"), success=False,
                                error="机器人正在执行其他命令；本请求未排队",
                                request_id=payload.get("request_id"))
            return
        try:
            threading.Thread(target=_run_motion_request, args=(topic, payload),
                             name="robot-command", daemon=True).start()
        except Exception:
            _motion_dispatch_lock.release()
            raise
        return
    _dispatch_payload(topic, payload)


def _dispatch_payload(topic, payload):

    # 按主题分发到对应组件
    if topic == common.TOPIC_CAMERA_CONTROL:
        # 相机控制命令（start/stop/save_photo/detect）
        camera.handle_control(payload)

    elif topic == common.TOPIC_JOINTS_CONTROL:
        # 关节运动命令（WBC/arms/head/joint 等）—— 需要 busy/idle 状态保护
        cmd = payload.get("command")
        print(f"\n[命令] joints/control: {cmd}")
        if common.get_state() == "busy":
            print(f"[命令] 有命令正在执行，拒绝: {cmd}")
            return False, "机器人正在执行其他命令"
        common.set_state("busy")
        success, error = True, ""
        try:
            joints.handle_control(payload)
        except Exception as e:
            success, error = False, str(e)
            print(f"[命令] 执行异常: {e}")
        finally:
            common.set_state("idle")
        return success, error

    elif topic == common.TOPIC_JOINTS_SAVE:
        # 数据持久化命令（save_joints/save_position/read/update/delete）
        cmd = payload.get("command")
        print(f"\n[命令] joints/save: {cmd}")
        joints.handle_save(payload)

    elif topic == common.TOPIC_STATUS_CONTROL:
        # 状态/点云控制命令（start_cloud/stop_cloud）
        status.handle_control(payload)

    elif topic == common.TOPIC_COMMANDS_DATA:
        # 动作命令（tts/grab/go/go_rel/offset_move/cam_head）
        cmd = payload.get("command")
        print(f"\n[命令] commands/data: {cmd}")
        return commands.handle_control(payload, notify=False)

    elif topic == common.TOPIC_MAP_CONTROL:
        # 地图点位命令（read_points/save_point）
        cmd = payload.get("command")
        print(f"\n[命令] map/control: {cmd}")
        map_module.handle_control(payload)

    elif topic == common.TOPIC_PROGRAMS_CONTROL:
        # 程序调试命令（run/debug/next/stop/copy/codes/read_files）
        cmd = payload.get("command")
        print(f"\n[命令] programs/control: {cmd}")
        programs.handle_control(payload)

    elif topic == common.TOPIC_MODBUS_CONTROL:
        # Modbus / S7 读写命令
        modbus.handle_control(payload)
        s7.handle_control(payload)

    elif topic == common.TOPIC_DATA_READ:
        _handle_data_read(payload)

    elif topic == common.TOPIC_DATA_WRITE:
        _handle_data_write(payload)

    else:
        print(f"[MQTT] 未识别的主题: {topic}")


# ═══════════════════════════════════════════════════════════
#  synch 数据同步处理
# ═══════════════════════════════════════════════════════════

def _handle_data_read(payload):
    """处理 /humanoid/data/read 请求，返回 synch 变量值。"""
    name = payload.get("name")
    request_id = payload.get("request_id")
    if not name:
        common.publish(common.TOPIC_DATA_RESPONSE, {
            "command": "read", "name": None, "value": None,
            "error": "missing name", "request_id": request_id,
        })
        return
    value = db.synch_read(name)
    common.publish(common.TOPIC_DATA_RESPONSE, {
        "command": "read", "name": name, "value": value,
        "request_id": request_id,
    })
    print(f"[Data] readData({name}) = {value}")


def _handle_data_write(payload):
    """处理 /humanoid/data/write 请求，更新 synch write 条目。"""
    name = payload.get("name")
    value = payload.get("value")
    request_id = payload.get("request_id")
    if not name:
        common.publish(common.TOPIC_DATA_RESPONSE, {
            "command": "write", "name": None,
            "error": "missing name", "request_id": request_id,
        })
        return
    ok = db.synch_write(name, value)
    common.publish(common.TOPIC_DATA_RESPONSE, {
        "command": "write", "name": name, "success": ok,
        "request_id": request_id,
    })
    if ok:
        print(f"[Data] setData({name}, {value}) 已更新 synch")
    else:
        print(f"[Data] setData({name}, {value}) 失败：未找到 write 条目")


# ═══════════════════════════════════════════════════════════
#  主入口
# ═══════════════════════════════════════════════════════════

def main():
    print("#" * 60)
    print("#   Humanoid 机器人控制服务 - 启动   #")
    print("#" * 60)
    print(f"joints 目录    : {common.JOINTS_DIR}")
    print(f"positions 目录 : {common.POSITIONS_DIR}")
    print(f"map_points 目录: {common.MAP_POINTS_DIR}")
    print(f"images 目录    : {common.IMAGE_SAVE_DIR}")
    print(f"detect 目录    : {common.DETECT_SAVE_DIR}")
    print(f"programs 目录  : {common.PROGRAMS_DIR}")
    print()

    # 1. 初始化 GDK（创建 Robot / Camera / Slam / Lidar / EE / Nav）
    common.init_gdk()

    # ── 拉起电量桥 web_bridge（电量发布 + 网页命令落盘；幂等、独立会话，主服务重启/停止均不影响）──
    try:
        import importlib.util as _ilu
        _wb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "runtime", "web_bridge.py")
        _spec = _ilu.spec_from_file_location("web_bridge", _wb_path)
        _wb = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_wb)
        _wb.ensure_web_bridge()
    except Exception as _e:
        print(f"[main] web_bridge 拉起失败: {_e}")

    # 2. 初始化内存 SQLite 数据库（从硬盘 JSON 文件导入数据）
    db.init_db()

    # 3. 确保数据目录存在
    os.makedirs(common.DATAS_DIR, exist_ok=True)
    os.makedirs(common.IMAGE_SAVE_DIR, exist_ok=True)
    os.makedirs(common.DETECT_SAVE_DIR, exist_ok=True)
    os.makedirs(common.PROGRAMS_DIR, exist_ok=True)

    # 4. 设置并连接 MQTT
    common.setup_mqtt(on_connect, on_message)

    # 5. 启动相机流发布线程（默认不发布，等待 start 命令）
    camera.start_streaming_thread()

    # 6. 启动状态发布线程（持续发布机器人状态）
    status.start_publishing_thread()

    # 7. 启动 Modbus 轮询线程（按配置 rate 周期读取寄存器）
    modbus.start_polling_thread()

    # 8. 启动 S7 轮询线程（按 datas/s7.json 周期读写 PLC）
    s7.start_polling_thread(auto_heartbeat_name="heart_beat_g2", heartbeat_interval_ms=500)

    print("\n[主循环] 服务已就绪，等待命令...")
    print("-" * 60)

    # 6. 进入 MQTT 消息循环
    try:
        common.mqtt_client.loop_forever()
    except KeyboardInterrupt:
        print("\n[退出] 用户中断")
    except Exception as e:
        print(f"[错误] {e}")
    finally:
        try:
            s7.stop_polling_thread()
        except Exception:
            pass
        try:
            common.mqtt_client.disconnect()
        except Exception:
            pass
        common.release_gdk()
        print("服务已停止")


if __name__ == "__main__":
    main()
