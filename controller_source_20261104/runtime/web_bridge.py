#!/usr/bin/env python3
"""Web 控制台桥接进程 (只读监控 + 命令落文件)。

职责:
1. 每 60s 子进程调 gdk_power_helper.py 读底盘电源状态,
   发布 retained JSON 到 /humanoid/battery/status (网页订阅展示)。
2. 订阅 /humanoid/web/control, 收到网页命令原样落盘到
   runtime 目录下 web_command.json (原子写), 由 workflow 轮询消费;
   消费后 workflow 可删除该文件, 或写入 ack 字段。

不执行任何机器人运动命令。
"""

import json
import os
import subprocess
import threading
import time

import paho.mqtt.client as mqtt

RUNTIME_DIR = os.path.dirname(os.path.abspath(__file__))
HELPER = os.path.join(RUNTIME_DIR, "gdk_power_helper.py")
COMMAND_FILE = os.path.join(RUNTIME_DIR, "web_command.json")
BATTERY_TOPIC = "/humanoid/battery/status"
CONTROL_TOPIC = "/humanoid/web/control"
PUBLISH_INTERVAL = 10.0

client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.reconnect_delay_set(1, 30)


def read_power():
    """子进程读电源状态, 返回 dict 或 None。"""
    try:
        proc = subprocess.run(
            ["/bin/bash", "-c",
             'source /home/agi/app/env.sh >/dev/null 2>&1; '
             f'exec timeout 20 python3 "{HELPER}"'],
            capture_output=True, text=True, timeout=25)
    except Exception as exc:
        print(f"[bridge] 读取电源状态失败: {exc}")
        return None
    for line in reversed((proc.stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                break
    print(f"[bridge] helper 无有效输出 (rc={proc.returncode})")
    return None


def publish_battery_loop():
    while True:
        p = read_power()
        if p is not None:
            p["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
            p["min_soc"] = min(p["battery_soc"]) if p["battery_soc"] else None
            client.publish(BATTERY_TOPIC, json.dumps(p, ensure_ascii=False),
                           qos=0, retain=True)
            print(f"[bridge] 电量已发布: min_soc={p['min_soc']:.1f}%")
        else:
            # 发布错误标记, 网页据此显示失联
            client.publish(BATTERY_TOPIC,
                           json.dumps({"error": "read_failed",
                                       "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}),
                           qos=0, retain=True)
        time.sleep(PUBLISH_INTERVAL)


def on_control(client_, userdata, msg):
    """网页命令 → 原子写 JSON 文件, workflow 轮询消费。"""
    try:
        payload = json.loads(msg.payload)
    except ValueError:
        print(f"[bridge] 非法命令载荷: {msg.payload[:100]!r}")
        return
    payload["recv_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    tmp = f"{COMMAND_FILE}.tmp.{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, COMMAND_FILE)
        print(f"[bridge] 命令已写入 {COMMAND_FILE}: {payload}")
    except OSError as exc:
        print(f"[bridge] 写命令文件失败: {exc}")


PID_FILE = os.path.join(RUNTIME_DIR, "web_bridge.pid")


def _bridge_alive():
    """按 pid 文件判断是否已有实例在跑, 并校验 cmdline 防止 pid 复用误判。"""
    try:
        with open(PID_FILE) as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            cmdline = f.read().decode("utf-8", "ignore")
        return "web_bridge.py" in cmdline
    except (OSError, ValueError):
        return False


def ensure_web_bridge():
    """供 main.py / workflow 调用: 若无实例则后台拉起 web_bridge。

    检查+拉起全程持排他锁 (fcntl.flock), 并发调用也不会多开。
    """
    import fcntl
    import sys
    lock_path = PID_FILE + ".lock"
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            if _bridge_alive():
                return
            subprocess.Popen(
                [sys.executable, os.path.abspath(__file__)],
                stdout=open(os.path.join(RUNTIME_DIR, "web_bridge.log"), "ab"),
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True)   # 脱离父进程会话, 主脚本退出不影响
            for _ in range(20):
                time.sleep(0.2)
                if _bridge_alive():
                    break
            print("[bridge] web_bridge 已由主脚本拉起")
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def main():
    client.on_message = on_control
    client.connect("localhost", 1883, 60)
    client.subscribe(CONTROL_TOPIC, qos=1)
    client.loop_start()

    with open(PID_FILE, "w") as f:
        f.write(str(os.getpid()))

    t = threading.Thread(target=publish_battery_loop, daemon=True)
    t.start()

    print(f"[bridge] 已启动: 电量每 {PUBLISH_INTERVAL:.0f}s 发布到 {BATTERY_TOPIC}, "
          f"命令写入 {COMMAND_FILE}")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
