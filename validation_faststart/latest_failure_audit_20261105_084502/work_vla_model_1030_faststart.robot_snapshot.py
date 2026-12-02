# 独立缩时测试入口；工艺动作与备份原版一致，仅更换推理会话。
from pathlib import Path
import os
import sys
import time

# 允许从任意工作目录直接运行本测试文件。
RUNTIME_DIR = Path(__file__).resolve().parents[1] / "runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from minth import Minth
from xichong_inference_1030_faststart import XichongInferenceSession
import json
import os
from pathlib import Path
import sys
import time
from datetime import datetime
from positioning import positioning


# 必须与 4090 Worker retained availability 中声明的推理配置一致。
INFERENCE_PROFILE = "H4_x2"
MODEL_ACTIONS_PER_WINDOW = 4
CONTROL_SAMPLES_PER_ACTION = 2


# ── 网页命令消费 (web_bridge 落盘 web_command.json) ──
COMMAND_FILE = "/data/wxf/wxf0721/runtime/web_command.json"
COMMAND_FRESH_SECONDS = 60.0   # 命令超过此秒数视为过期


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

CYCLE_LIMIT = int(os.environ.get("XICHONG_WORKFLOW_CYCLES", "0"))
if CYCLE_LIMIT < 0:
    raise ValueError("XICHONG_WORKFLOW_CYCLES 必须为 0（连续运行）或正整数")

from web_bridge import ensure_web_bridge
ensure_web_bridge()

G2 = Minth.G2()
inference_session = None
try:
    G2.WBC("PP_STANDBY")
    G2.setData("is_pick_done",0)
    G2.setData("is_place_done",0)
    G2.setData("is_running",1)
    G2.GRIPPER({"right":-0.76})
    G2.GO(0)
    cycle_number = 0
    while CYCLE_LIMIT == 0 or cycle_number < CYCLE_LIMIT:
        try:  # XICHONG_CYCLE_RECOVERY 单轮异常不终止持续运行
            ensure_web_bridge()
            cycle_number += 1
            cycle_started = time.monotonic()
            print("[workflow] ===== 第 %d 轮开始%s =====" % (
                cycle_number,
                "（连续运行）" if CYCLE_LIMIT == 0 else "/%d" % CYCLE_LIMIT,
            ))    
            G2.setData("is_running",1)
            G2.GO(1)
            G2.TTS("铣冲场景,执行抓取动作")
            #G2.waitData("is_pickable",1)
            G2.WBC("PP_PRE_PICK")
            G2.WBC("PPP_PRE_PICK")

            _err = positioning("/data/wxf/wxf0721/runtime/references-tag/reference_id3_id4.json", G2,
                                max_rounds=1, max_chassis_rounds=0)

            final_err_x=final_err_y=float(0.0)
            if _err is not None:
                final_err_x = float(-_err[0])   # 底盘系误差x取负 = 修正量 (mm), x 前
                final_err_y = float(-_err[1])   # 底盘系误差y取负 = 修正量 (mm), y 左
                print(f"[臂补偿] 底盘系修正 x={final_err_x:+.2f}mm, y={final_err_y:+.2f}mm "
                        f"(残余误差 x={_err[0]:+.2f}, y={_err[1]:+.2f}, z={_err[2]:+.2f})")
            else:
                print("[臂补偿] 无测量结果")
            G2.OFFSET({"ry": final_err_y,"rx": final_err_x})

            G2.OFFSET({"rx": 10, "rz": 25})
            # G2.OFFSET({"rx": 30, "rz": 25})
            # G2.OFFSET({"rz": 15})
            time.sleep(4)
            G2.GRIPPER({"right": 0.0})            # 5. 闭合夹爪
            G2.OFFSET({"rz": 45})          

            G2.WBC("PP_LIFT")
            G2.REL({"x":-0.3})
            # G2.WBC("PP_STANDBY")

            G2.WBC("inference_pose")
            inference_session = XichongInferenceSession(
                inference_profile=INFERENCE_PROFILE,
                model_actions_per_window=MODEL_ACTIONS_PER_WINDOW,
                control_samples_per_action=CONTROL_SAMPLES_PER_ACTION,
            )
            inference_session.prepare()
            inference_session.mark_navigation_started()
            # print(G2.readData("is_pickable"))
            # print(G2.readData("is_pickable"))

            G2.TTS("抓料完成,告知传送带重置")
            G2.setData("is_pick_done",1)
            time.sleep(0.2)
            G2.setData("is_pick_done",1)
            time.sleep(0.2)
            G2.setData("is_pick_done",1)
            time.sleep(2)
            G2.setData("is_pick_done",0)

            #G2.waitData("is_placeable",1)
            G2.TTS("转向,执行上料放置")
            G2.REL({"yaw_rad": -3.10})
            time.sleep(1)
            G2.REL({"x":-0.1})

            # PREPARE 只做被动桥接准备，可与 GO(13) 导航重叠；正式 START
            # 仍然严格等到点位 13 到位后才发送。

            G2.GO(13)
            inference_session.mark_navigation_finished()
            inference_session.start_and_wait()
            inference_session.close()
            inference_session = None

            # G2.WBC("PP_PRE_PLACE1")cycle_number......................................................
            # G2.WBC("PP_PLACE")	
            # G2.OFFSET({"rx": 10})
            # G2.GRIPPER({"right":-0.76})
            # G2.OFFSET({"rz":-30})
            # G2.OFFSET({"rx":-100})
            G2.TTS("已放置,将后退,然后告知工位加工")
            G2.REL({"x":-0.7})
            G2.WBC("PP_STANDBY")


            # 只有推理确认 DONE 后才通知工位放料完成。
            G2.setData("is_place_done",1)
            time.sleep(1)           
            G2.setData("is_place_done",0)
            print("[workflow]========================================================="
            " ===== 第 %d 轮完成，总耗时 %.3fs =======================================" % (
                cycle_number, time.monotonic() - cycle_started))
            G2.TTS(f"第{cycle_number}轮完成")
            G2.setData("is_place_done",0)

            if pop_web_command("huandian"):
                G2.TTS("开始换电")
                G2.GO(2)
                G2.GO(3)
                G2.GO(4)
                G2.GO(5)
                G2.GO(6)
                G2.GO(7)
                while not pop_web_command("huandian_done"):
                    G2.TTS("换电等待中")
                    time.sleep(5)
                G2.TTS("换电完成")
                G2.GO(8)
                G2.GO(9)
                G2.GO(10)
                G2.GO(11)
                G2.GO(12)
                G2.GO(0)
        except KeyboardInterrupt:
            # Ctrl+C 必须向外传播, 由外层统一停止并恢复控制模式。
            raise
        except Exception as _cycle_exc:  # XICHONG_CYCLE_RECOVERY
            print("[workflow] 第 %d 轮异常, 将清理并继续下一轮: %s"
                  % (cycle_number, _cycle_exc))
            # 1) 清理本轮推理会话: 向 Worker 发 CANCEL 并等待机器人侧清理, 使其回到 READY。
            if inference_session is not None:
                try:
                    inference_session.close(wait_for_cleanup=True)
                except Exception as _close_exc:
                    print("[workflow] 推理会话清理失败(忽略): %s" % _close_exc)
                finally:
                    inference_session = None
            # 2) 复位机器人: 先恢复控制模式, 再回到安全站位与起点, 避免带半途姿态开下一轮。
            try:
                if not G2.RESTORE_CONTROL_MODE():
                    print("[workflow] 警告: 恢复示教控制模式失败")
            except Exception as _mode_exc:
                print("[workflow] 警告: 恢复控制模式异常: %s" % _mode_exc)
            for _recover_step in ("gripper", "standby", "home"):
                try:
                    if _recover_step == "gripper":
                        G2.GRIPPER({"right": -0.76})
                    elif _recover_step == "standby":
                        G2.WBC("PP_STANDBY")
                    elif _recover_step == "home":
                        G2.GO(0)
                except Exception as _recover_exc:
                    print("[workflow] 复位步骤 %s 失败(继续): %s"
                          % (_recover_step, _recover_exc))
            # 3) 复位工位交互状态位。
            try:
                G2.setData("is_pick_done", 0)
                G2.setData("is_place_done", 0)
            except Exception:
                pass
            print("[workflow] 第 %d 轮恢复完成, 进入下一轮。" % cycle_number)
            time.sleep(1)
            continue



except KeyboardInterrupt:
    print("\n[workflow] 收到 Ctrl+C，开始释放当前任务并恢复示教控制模式")
finally:
    if inference_session is not None:
        inference_session.close(wait_for_cleanup=True)
    try:
        # Minth 在首次 Ctrl+C 后会先等待当前动作服务端收尾；此处再恢复位置
        # 模式，避免控制器停留在推理/轨迹模式导致示教请求超时。
        if not G2.RESTORE_CONTROL_MODE():
            print("[workflow] 警告：动作服务未能恢复示教控制模式")
    except Exception as exc:
        print("[workflow] 警告：恢复示教控制模式失败: %s" % exc)
    G2.setData("is_pick_done",0)
    G2.setData("is_place_done",0)
    G2.setData("is_running",0)
    G2.close()
