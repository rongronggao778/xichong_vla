from pathlib import Path
import os
import sys
import time

# 允许从任意工作目录直接运行本测试文件。
RUNTIME_DIR = Path(__file__).resolve().parents[1] / "runtime"
if str(RUNTIME_DIR) not in sys.path:
    sys.path.insert(0, str(RUNTIME_DIR))

from minth import Minth
from xichong_inference_1030 import XichongInferenceSession


# 必须与 4090 Worker retained availability 中声明的推理配置一致。
INFERENCE_PROFILE = "H4_x2"
MODEL_ACTIONS_PER_WINDOW = 4
CONTROL_SAMPLES_PER_ACTION = 2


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

G2 = Minth.G2()
inference_session = None
try:
    G2.WBC("PP_STANDBY")
    G2.setData("is_pick_done",0)
    G2.setData("is_pick_done",0)
    G2.setData("is_place_done",0)
    G2.setData("is_place_done",0)
    G2.setData("is_running",1)

    cycle_number = 7
    while CYCLE_LIMIT == 0 or cycle_number < CYCLE_LIMIT:
        cycle_number += 1
        cycle_started = time.monotonic()
        print("[workflow] ===== 第 %d 轮开始%s =====" % (
            cycle_number,
            "（连续运行）" if CYCLE_LIMIT == 0 else "/%d" % CYCLE_LIMIT,
        ))
        G2.setData("is_running",1)
        G2.waitData("is_pickable",1)
        G2.TTS("铣冲场景,执行抓取动作")
        G2.REL({"x":-0.1})
        G2.GO(1)
        time.sleep(4)
        G2.GRIPPER({"right":-0.76})
        G2.WBC("PP_STANDBY")
        G2.WBC("PP_PRE_PICK")
        G2.WBC("PP_PICK1")
        G2.OFFSET({"rz":5})
        G2.OFFSET({"rz":10})
        G2.OFFSET({"rz":10})
        G2.setData("is_place_done",0)

        G2.OFFSET({"rx":3})
        G2.OFFSET({"rz":10})
        
        G2.OFFSET({"rx":-3})
        G2.OFFSET({"rx":3})
        G2.OFFSET({"rz":10})
        time.sleep(4)
        G2.GRIPPER({"right":-0.0})
        G2.OFFSET({"rz":15})

        G2.WBC("PP_LIFT")
        G2.REL({"x":-0.3})
        # G2.WBC("PP_STANDBY")

        G2.WBC("inference_pose")
        inference_session = XichongInferenceSession(
            inference_profile=INFERENCE_PROFILE,
            model_actions_per_window=MODEL_ACTIONS_PER_WINDOW,
            control_samples_per_action=CONTROL_SAMPLES_PER_ACTION,
            operator_confirmation_required=False,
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

    # if 2>1:


        G2.waitData("is_placeable",1)
        G2.TTS("转向,执行上料放置")
        G2.REL({"yaw_rad": -3.10})
        time.sleep(1)
        G2.REL({"x":-0.1})

        # PREPARE 只做被动桥接准备，可与 GO(33) 导航重叠；正式 START
        # 仍然严格等到点位 33 到位后才发送。

        G2.GO(2)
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
