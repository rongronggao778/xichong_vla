from pathlib import Path
import sys
import time

import tag_correct

from minth import Minth
from xichong_inference import XichongInferenceSession


class CheckedG2(Minth.G2):
    """本工艺任一动作失败/超时立即退出，不继续发后续位移或闭爪。

    退出脚本不等于硬件急停，亦不自动回位或开爪。
    """
    def _send_and_wait(self, cmd, data=None):
        if not super()._send_and_wait(cmd, data):
            raise RuntimeError(f"工艺已中止：{cmd} 失败或超时；未执行后续动作")
        return True

G2 = CheckedG2()
inference_session = None
try:
    G2.WBC("PP_STANDBY")
    G2.setData("is_pick_done",0)
    G2.setData("is_pick_done",0)
    G2.setData("is_place_done",0)
    G2.setData("is_place_done",0)
    G2.setData("is_running",1)


    while True:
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

        G2.waitData("is_placeable",1)
        G2.TTS("转向,执行上料放置")
        G2.REL({"yaw_rad": -3.10})
        time.sleep(1)
        G2.REL({"x":-0.1})
        G2.WBC("inference_pose")

        # 新版 worker 的 PREPARE 只做被动桥接和控制器复核，不触发推理动作，
        # 允许与去点位 33 的导航重叠。START 仍严格等到 GO(33) 完成后发送。
        inference_session = XichongInferenceSession()
        inference_session.prepare()
        inference_session.mark_navigation_started()
        # G2.GO(0)
        G2.GO(33)
        inference_session.mark_navigation_finished()

        # G2.WBC("PP_PRE_PLACE1")
        # G2.WBC("PP_PRE_PLACE_LIFT")	
        # G2.WBC("PP_PLACE")	
        # G2.OFFSET({"rx": 10})
        # G2.GRIPPER({"right":-0.76})
        # G2.OFFSET({"rz":-30})
        # G2.OFFSET({"rx":-100})
        # G2.WBC("PP_STANDBY")
        # G2.TTS("已放置,将后退,然后告知工位加工")
        # G2.REL({"x":-0.7})

        # 点位 33 到位后立即启动正式放料，不再插入传统运动命令。
        inference_session.start_and_wait()
        inference_session.close()
        inference_session = None

        # G2.WBC("PP_PRE_PLACE1")
        # G2.WBC("PP_PRE_PLACE_LIFT")	
        # G2.WBC("PP_PLACE")	
        # G2.OFFSET({"rx": 10})
        # G2.GRIPPER({"right":-0.76})
        # G2.OFFSET({"rz":-30})
        # G2.OFFSET({"rx":-100})
        # G2.WBC("PP_STANDBY")
        G2.TTS("已放置,将后退,然后告知工位加工")
        G2.REL({"x":-0.7})

        
        G2.setData("is_place_done",1)
        time.sleep(1)           
        G2.setData("is_place_done",0)
finally:
    if inference_session is not None:
        inference_session.close()
    G2.setData("is_pick_done",0)
    G2.setData("is_place_done",0)
    # G2.setData("is_running",0)
