import json
import math
import os
import sys
import time
from datetime import datetime
import minth
# import tag_correct
from positioning import positioning

# 手臂 OFFSET 补偿执行方式: True=打印偏移量后自动执行; False=打印后等人工确认 (输入 y 执行)
ARM_OFFSET_AUTO_RUN = True


class CheckedG2(minth.G2):
    """任一动作失败/超时立即中止，不继续执行后续位移或闭爪。

    退出脚本不等于硬件急停，亦不自动回位或开爪。
    """

    def _send_and_wait(self, cmd, data=None):
        if not super()._send_and_wait(cmd, data):
            raise RuntimeError(f"工艺已中止：{cmd} 失败或超时；未执行后续动作")
        return True


# ── 网页命令消费 (web_bridge 落盘 web_command.json) ──
COMMAND_FILE = "/data/cg/runtime/web_command.json"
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


def main():
    # ── 自动拉起 web_bridge (电量发布 + 网页命令落盘, 幂等) ──
    from web_bridge import ensure_web_bridge
    ensure_web_bridge()

    robot = CheckedG2(timeout=60)

    try:
        robot.TTS("开始运行")
        robot.setData("is_running",1)
        robot.GRIPPER({"right": -0.75})          # 16. 打开夹爪
        robot.setData("is_pick_done",0)
        robot.setData("is_place_done",0)
        robot.WBC("B_standby")                                 # 1. 待机姿态
        robot.GO(1)                                            # 2. 导航到取货点
        i = 45
        while True:
            # ════════════════════════════════════════════════════
            # 取货阶段
            # ════════════════════════════════════════════════════
            robot.GRIPPER({"right": -0.75})          # 0. 打开夹爪
            robot.WBC("B_standby")                                 # 1. 待机姿态
            robot.GO(0)                                            # 2. 导航到取货点

            robot.WBC("B_pick4")                                    # 4. 抓取姿态
            # 等待 PLC 信号: 上料可取
            robot.setData("is_running",1)
            time.sleep(1)
            t =0 
            while robot.readData("is_pickable") != 1 :
                t+=1
                if t > 20:
                    robot.setData("is_running",1)
                    robot.setData("is_pick_done",1)
                    t = 0
                    time.sleep(1)
                    robot.setData("is_pick_done",0)
                print(f"等待允许取{i}")
                time.sleep(0.5)

            _err = positioning("/data/cg/runtime/references-tag/reference_id3_id4.json", robot,
                               max_rounds=1, max_chassis_rounds=0)
            robot.ARMS("B_pickkkk")                                    # 4. 抓取姿态

            final_err_x=final_err_y=float(0.0)
            if _err is not None:
                final_err_x = float(-_err[0])   # 底盘系误差x取负 = 修正量 (mm), x 前
                final_err_y = float(-_err[1])   # 底盘系误差y取负 = 修正量 (mm), y 左
                print(f"[臂补偿] 底盘系修正 x={final_err_x:+.2f}mm, y={final_err_y:+.2f}mm "
                      f"(残余误差 x={_err[0]:+.2f}, y={_err[1]:+.2f}, z={_err[2]:+.2f})")
            else:
                print("[臂补偿] 无测量结果")
            robot.OFFSET({"ry": final_err_y,"rx": final_err_x})

            # tag_correct.tag_correct(G2=robot)
            robot.OFFSET({"rx": 10, "rz": 25})
            # robot.OFFSET({"rx": 30, "rz": 25})
            # robot.OFFSET({"rz": 15})
            time.sleep(4)
            robot.GRIPPER({"right": 0.0})            # 5. 闭合夹爪
            robot.GRIPPER({"right": 0.0})            # 5. 闭合夹爪
            robot.OFFSET({"rz": 45,"ry": -5})           

            # robot.WBC("B_pickup")   
            robot.WBC("B_pickup1")   
            robot.REL({"x":-0.4})                                 # 4. 抓取姿态

            robot.setData("is_pick_done",1)
            robot.TTS("取料完成")
            # robot.WBC("B_standby")                                 # 9. 待机姿态
            robot.setData("is_pick_done",1)
            time.sleep(0.5)
            robot.setData("is_pick_done",0)
            # robot.GO(2)
            robot.REL({"yaw_rad": 3.14})                                 # 4. 抓取姿态
            robot.setData("is_pick_done",0)
            robot.setData("is_running",1)
            # ════════════════════════════════════════════════════
            # 放货阶段
            # ════════════════════════════════════════════════════

            t =0 
            while robot.readData("is_placeable") != 1 :
                t+=1
                if t > 20:
                    robot.setData("is_running",1)
                    robot.setData("is_place_done",1)
                    t = 0
                    time.sleep(1)
                    robot.setData("is_place_done",0)
                print(f"等待允许放{i}")
                time.sleep(0.5)

            
            # robot.WBC("B_pre_place")                              # 13. 预放置点1
            robot.GO(2)    
            time.sleep(1)                                        # 12. 导航到放货点
            # 纠偏: 拍照→转腰→再拍照验证 (最多 2 次拍照, 底盘不动);
            # 返回机器人底盘系残余误差 [x, y, z] (mm)
            _err = positioning("/data/cg/runtime/references-tag/reference_id13_id14.json", robot,
                               max_rounds=1, max_chassis_rounds=0)
            robot.ARMS("B_place0")                                   # 15. 放货姿态
            # time.sleep(2)
            # robot.GRIPPER({"right": -0.75})          # 16. 打开夹爪
            # time.sleep(1)
            # robot.GRIPPER({"right": -0.75})          # 16. 打开夹爪

            final_err_x=final_err_y=float(0.0)
            if _err is not None:
                final_err_x = float(-_err[0])   # 底盘系误差x取负 = 修正量 (mm), x 前
                final_err_y = float(-_err[1])   # 底盘系误差y取负 = 修正量 (mm), y 左
                print(f"[臂补偿] 底盘系修正 x={final_err_x:+.2f}mm, y={final_err_y:+.2f}mm "
                      f"(残余误差 x={_err[0]:+.2f}, y={_err[1]:+.2f}, z={_err[2]:+.2f})")
                time.sleep(4)
                robot.OFFSET({"ry": final_err_y*1.5-20,"rx": final_err_x,"rz":-20})                  
            else:
                robot.OFFSET({"ry": -20})                  
            time.sleep(2)
            robot.GRIPPER({"right": -0.75})          # 16. 打开夹爪
            time.sleep(1)
            robot.GRIPPER({"right": -0.75})          # 16. 打开夹爪
            time.sleep(4)
            robot.OFFSET({"rz": -30})          
            robot.REL({"x":-0.4})       
            # time.sleep(1)
            robot.setData("is_place_done",1)
            robot.TTS("放料完成")
            robot.setData("is_place_done",1)
            robot.WBC("B_standby")                                 # 18. 待机姿态
            robot.setData("is_place_done",0)
            # robot.GO(1)
            # time.sleep(0.5)         
            i=i+1
            robot.TTS(f"开始第{i+1}轮")
            robot.setData("is_place_done",0)
            print(f'''
                # ════════════════════════════════════════════════════
                # 第{i}轮结束，开始第{i+1}轮 ############################
                # ════════════════════════════════════════════════════
                ''')
            if pop_web_command("huandian"):
                robot.TTS("达到换电次数，开始换电")
                robot.GO(1)
                robot.TTS("前往换电中，注意避让")
                robot.GO(3)
                robot.TTS("前往换电中，注意避让")
                robot.GO(4)
                robot.TTS("前往换电中，注意避让")
                robot.GO(5)
                robot.TTS("前往换电中，注意避让")
                robot.GO(6)
                robot.TTS("前往换电中，注意避让")
                # ==================等待换电完成 (网页"换电完成"按钮触发) ==================
                while not pop_web_command("huandian_done"):
                    time.sleep(5)
                    robot.TTS ("等待换电完成")
                print("[网页命令] 换电完成确认, 继续流程")
                time.sleep(5)

                robot.TTS ("等待换电完成")
                robot.GO(7)
                robot.TTS ("前往工作区，注意避让")
                robot.GO(8)
                robot.TTS ("前往工作区，注意避让")
                robot.GO(9)
                robot.TTS ("前往工作区，注意避让")
                robot.GO(1)
                robot.TTS ("前往工作区，注意避让")
        
    finally:
        robot.setData("is_running",0)
        robot.setData("is_pick_done",0)
        robot.setData("is_place_done",0)
        robot.close()


if __name__ == "__main__":
    sys.exit(main())