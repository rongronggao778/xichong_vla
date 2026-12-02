import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime

import tag_correct

from minth import Minth


# ── 网页命令消费 (web_bridge 落盘 web_command.json) ──
COMMAND_FILE = "/data/wxf/wxf0721/runtime/web_command.json"
COMMAND_FRESH_SECONDS = 120.0   # 命令超过此秒数视为过期


def pop_web_command(cmd):
    """读取网页命令: cmd 匹配且时间戳新鲜 → 删除文件并返回 True; 否则返回 False。

    - 文件不存在 → False
    - cmd 不匹配 / 时间戳缺失或无法解析 / 超过 120s → 删除文件, False
    - 匹配且新鲜 → 删除文件, True (消费即删, 不会重复触发)
    """
    if not os.path.exists(COMMAND_FILE):
        return False
    try:
        with open(COMMAND_FILE, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"[网页命令] 读取失败, 忽略: {exc}")
        return False
    try:
        os.remove(COMMAND_FILE)
    except OSError:
        pass
    recv = payload.get("recv_time", "")
    try:
        age = time.time() - datetime.strptime(recv, "%Y-%m-%d %H:%M:%S").timestamp()
    except ValueError:
        print(f"[网页命令] 时间戳无法解析({recv!r}), 忽略")
        return False
    if payload.get("cmd") == cmd:
        if age <= COMMAND_FRESH_SECONDS:
            print(f"[网页命令] 收到 {cmd} (id={payload.get('id')}, {age:.0f}s 前发出)")
            return True
        print(f"[网页命令] {cmd} 已过期 ({age:.0f}s 前), 忽略")
        return False
    print(f"[网页命令] 忽略不匹配命令: {payload.get('cmd')}")
    return False


class CheckedG2(Minth.G2):
    """本工艺任一动作失败/超时立即退出，不继续发后续位移或闭爪。

    退出脚本不等于硬件急停，亦不自动回位或开爪。
    """
    def _send_and_wait(self, cmd, data=None):
        if not super()._send_and_wait(cmd, data):
            raise RuntimeError(f"工艺已中止：{cmd} 失败或超时；未执行后续动作")
        return True

G2 = Minth.G2()

# ── 自动拉起 web_bridge (电量发布 + 网页命令落盘, 幂等) ──
from web_bridge import ensure_web_bridge
ensure_web_bridge()

try:
    # ── 网页触发换电: 原地等待完成确认 (不导航) ──
    if pop_web_command("huandian"):
        G2.TTS("开始换电, 机器人原地等待")
        print("[网页命令] 触发换电, 原地等待网页确认...")
        while not pop_web_command("huandian_done"):
            time.sleep(5)
        G2.TTS("换电完成")
        print("[网页命令] 换电完成确认, 继续流程")

    G2.WBC("PP_STANDBY")
    G2.setData("is_pick_done",0)
    G2.setData("is_place_done",0)
    G2.setData("is_running",1)
    time.sleep(1)
    G2.setData("is_pick_done",1)
    time.sleep(1)
    G2.setData("is_pick_done",0)
    while False:
        G2.setData("is_running",1)
        G2.waitData("is_pickable",1)
        G2.TTS("铣冲场景,执行抓取动作")
        # G2.REL({"x":-0.1})
        G2.GO(1)
        # time.sleep(4)
        G2.GRIPPER({"right":-0.76})
        G2.WBC("PP_STANDBY")
        # G2.WBC("PP_PRE_PICK")
        # G2.WBC("PP_PICK")
        G2.WBC("PP_PRE")
        # G2.OFFSET({"rz":5})
        # G2.OFFSET({"rz":10})
        # G2.OFFSET({"rz":10})
        # G2.setData("is_place_done",0)
        tag_correct.tag_correct(G2=G2)
        G2.OFFSET({"rx": 30, "rz": 20})

        # G2.OFFSET({"rx":3})
        
        # G2.OFFSET({"rx":-3})
        # G2.OFFSET({"rx":3})
        # G2.OFFSET({"rz":10})
        time.sleep(4)
        G2.GRIPPER({"right":-0.0})
        G2.OFFSET({"rz":60})

        G2.WBC("PP_LIFT")
        G2.REL({"x":-0.3})
        G2.WBC("PP_STANDBY")
        G2.TTS("抓料完成,告知传送带重置")

        # print(G2.readData("is_pickable"))
        # print(G2.readData("is_pickable"))

        G2.setData("is_pick_done",1)
        time.sleep(2)
        G2.setData("is_pick_done",0)

    # if 2>1:
        G2.setData("is_running",1)
        G2.waitData("is_placeable",1)
        G2.TTS("转向,执行上料放置")
        G2.REL({"yaw_rad": -3.10})
        time.sleep(1)
        G2.REL({"x":-0.1})
        G2.WBC("qqqqqqqqqqq")
        G2.GO(0)
        G2.WBC("PP_STANDBY")
        G2.WBC("PP_PRE_PLACE1")
        G2.WBC("PP_PRE_PLACE_LIFT")	
        G2.WBC("PP_PLACE")	
        G2.OFFSET({"rx": 10})
        G2.GRIPPER({"right":-0.76})
        G2.OFFSET({"rz":-30})
        G2.OFFSET({"rx":-100})
        G2.WBC("PP_STANDBY")
        G2.TTS("已放置,将后退,然后告知工位加工")
        G2.REL({"x":-0.7})
        G2.setData("is_place_done",1)
        time.sleep(1)           
        G2.setData("is_place_done",0)
finally:
    G2.setData("is_pick_done",0)
    G2.setData("is_place_done",0)
    # G2.setData("is_running",0)
