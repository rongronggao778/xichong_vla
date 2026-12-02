#!/usr/bin/env python3
"""AGI1 continuous inference. Ctrl+C requests robot SafeStop independently of inference."""

import argparse
import datetime
import json
import os
from pathlib import Path
import queue
import shlex
import signal
import subprocess
import threading
import time


REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REMOTE_GUARD = r"""
import json,sys,time
from pathlib import Path
assert 'G2A0104C300331' in Path('/data/version/aid_info.yaml').read_text(), 'Wrong robot'
sys.path.insert(0,'@AGI1_RELEASE@')
from g2_groot_breakpoint_micro_test import SafeStopChannel
from g2_ptp_clock import PTPClock
import agibot_gdk as g
stopper=SafeStopChannel(); robot=g.Robot(); clock=PTPClock()
armed=False
try:
 print('GUARD_READY',flush=True)
 while True:
  command=sys.stdin.readline()
  if not command: break
  command=command.strip()
  if command=='ARM':
   armed=True;print('GUARD_ARMED',flush=True)
  elif command=='DISARM':
   armed=False;print('GUARD_DISARMED',flush=True);break
  elif command=='STOP': break
finally:
 if armed:
  result=stopper.safe_stop()
  acknowledged=result.get('verified') is True or (result.get('result')==1 and result.get('reason')=='软急停已执行，无须重复执行')
  result['stop_request_acknowledged']=acknowledged
  stable=0;previous=0;deadline=time.monotonic()+2
  while time.monotonic()<deadline:
   state=robot.get_motion_control_status();j=robot.get_joint_states()
   stamp=int(j['timestamp']);age=(clock.now_ns()-stamp)/1e9
   speed=max(abs(float(x['velocity'])) for x in j['states'])
   stable=stable+1 if acknowledged and int(state.mode)==0 and 0<=age<.1 and speed<.01 and stamp>previous else 0
   previous=stamp
   result.update(mode=int(state.mode),feedback_age_s=age,max_joint_speed_rad_s=speed,stopped_feedback_verified=stable>=3)
   if stable>=3:break
   time.sleep(.05)
  print('STOP_RESULT='+json.dumps(result),flush=True)
 clock.close();stopper.close()
"""


def summary_reports_collision(summary):
    message = str(summary.get("robot_error", "")).lower().replace(" ", "")
    return "collisiondetected" in message or (
        "pairs=" in message and "pairs=[],[]" not in message
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="仅显示配置，不连接、不运动")
    parser.add_argument("--resume", type=Path, help="续接指定的放料运行目录")
    parser.add_argument("--hold-only", action="store_true", help="仅放料位保持，不松爪返回")
    parser.add_argument(
        "--coupled-window",
        action="store_true",
        help="显式验证一个机械臂/夹爪联合窗口，不代表完整任务",
    )
    parser.add_argument(
        "--coupled-workflow",
        action="store_true",
        help="连续配对执行放料、模型松爪和模型返回；反馈确认返回终点后完成",
    )
    parser.add_argument(
        "--mirrored-workflow",
        action="store_true",
        help="Use the recorded AGI1 mirrored station for paired full workflow",
    )
    parser.add_argument("--single-step", action="store_true", help="One bounded model action with independent operator stop")
    args = parser.parse_args(argv)
    if args.single_step and (args.resume or args.hold_only or args.coupled_window or args.coupled_workflow or args.mirrored_workflow):
        parser.error("single-step cannot combine with workflow options")
    if args.mirrored_workflow:
        if args.coupled_window or args.coupled_workflow:
            parser.error("mirrored workflow selects its own coupled profile")
        args.coupled_workflow = True
    if (args.coupled_window or args.coupled_workflow) and (args.resume or args.hold_only):
        parser.error("coupled execution cannot combine with resume or hold-only")
    if args.coupled_window and args.coupled_workflow:
        parser.error("choose one window or full coupled workflow")
    config = REPO / "agibot/deploy/agi2_groot_n17/config.json"
    cfg = json.loads(config.read_text())
    profile_override = os.environ.get("AGI1_CONTINUOUS_PROFILE_OVERRIDE")
    profile_path = (
        Path(profile_override).resolve()
        if profile_override
        else config.with_name("continuous_profile.json")
    )
    profile = json.loads(profile_path.read_text())
    if cfg["robot_ssh"] != "agi@10.42.1.101" or profile["robot_id"] != "G2A0104C300331":
        raise RuntimeError("目标必须是 AGI1")
    if profile["task_kind"] != "right_arm_place_and_hold":
        raise RuntimeError("任务配置已改变，请核对后更新此入口")
    output = HERE / "inference_runs" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    command = [
        str(REPO / ".venv/bin/python"),
        "-u",
        str(REPO / "agibot/scripts/run_agi2_groot.py"),
        "--config",
        str(config),
        "--mode",
        "continuous",
        "--output",
        str(output),
    ]
    if args.single_step:
        command[command.index("--mode") + 1] = "single"
    elif args.coupled_window or args.coupled_workflow:
        selected_profile = (
            profile_path
            if args.coupled_workflow and profile_override
            else config.with_name(
                "mirrored_workflow_profile.json"
                if args.mirrored_workflow
                else "coupled_workflow_profile.json"
                if args.coupled_workflow
                else "coupled_window_profile.json"
            )
        )
        command.extend(
            [
                "--continuous-profile",
                str(selected_profile),
            ]
        )
        if args.mirrored_workflow:
            command.extend(
                ["--station-reference", str(config.with_name("mirrored_station_reference.json"))]
            )
    elif not args.hold_only:
        command = [
            str(REPO / ".venv/bin/python"),
            "-u",
            str(REPO / "agibot/scripts/run_agi2_full_workflow.py"),
            "--output",
            str(output),
        ]
        if args.resume:
            command.extend(["--resume", str(args.resume.resolve())])
    elif args.resume:
        parser.error("--resume 只用于完整流程")
    print(
        "AGI1：仅执行首个模型动作，不执行夹爪动作。"
        if args.single_step
        else "AGI1：连续机械臂/右夹爪联合推理，实际松爪后继续返回，终点反馈确认后完成。"
        if args.coupled_workflow
        else "AGI1：一个机械臂/右夹爪联合窗口，完成后结束，不代表完整任务。"
        if args.coupled_window
        else "AGI1：放料推理 → 模型决定松右爪 → 模型返回推理。"
        if not args.hold_only
        else "AGI1：仅放料位保持夹持。",
        flush=True,
    )
    print("Ctrl+C 通过独立通道请求停止。夹爪动作仍需通过模型及到位检查。", flush=True)
    print("日志：" + str(output), flush=True)
    if args.dry_run:
        print(shlex.join(command))
        return 0
    env = os.environ.copy()
    env.pop("LD_LIBRARY_PATH", None)
    env.pop("LD_PRELOAD", None)
    env["PYTHONUNBUFFERED"] = "1"
    from agibot.scripts.run_agi2_groot import ssh_base
    ssh = ssh_base(cfg) + [cfg["robot_ssh"],
        "source /home/agi/app/env.sh /home/agi/app >/dev/null; " + shlex.join(["python3", "-u", "-c", REMOTE_GUARD])]
    interrupted = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: interrupted.set())
    guard = child = None
    lines = queue.Queue()
    events = []
    stopping = False

    def signal_child(sig):
        if child and child.poll() is None:
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass

    def send(message):
        guard.stdin.write(message + "\n")
        guard.stdin.flush()

    def expect(marker, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if interrupted.is_set():
                raise InterruptedError("用户停止")
            try:
                line = lines.get(timeout=0.05)
            except queue.Empty:
                if guard.poll() is not None:
                    raise RuntimeError("停止通道已断开")
                continue
            if line == marker:
                return
        raise RuntimeError("停止通道启动超时")

    try:
        guard = subprocess.Popen(
            ssh,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )

        def read_guard():
            for line in guard.stdout:
                line = line.strip()
                events.append(line)
                lines.put(line)

        threading.Thread(target=read_guard, daemon=True).start()
        expect("GUARD_READY", 15)
        send("ARM")
        expect("GUARD_ARMED", 3)
        if interrupted.is_set():
            raise InterruptedError("用户停止")
        child = subprocess.Popen(command, cwd=REPO, env=env, start_new_session=True)
        print("推理已启动；按 Ctrl+C 停止。网络异常时请使用现场急停。", flush=True)
        while child.poll() is None:
            if interrupted.wait(0.05):
                raise InterruptedError("用户按下 Ctrl+C / 收到终止信号")
            if guard.poll() is not None:
                raise RuntimeError("独立停止通道断开")
        if child.returncode:
            summary_path = output / "summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            if not summary_reports_collision(summary):
                send("DISARM")
                expect("GUARD_DISARMED", 3)
                print(
                    "推理异常退出；未报告碰撞，停止通道已解除监控，未请求软停止。",
                    flush=True,
                )
                return child.returncode
            raise RuntimeError(f"推理退出，退出码 {child.returncode}")
        send("DISARM")
        expect("GUARD_DISARMED", 3)
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        stopping = True
        print(f"正在停止：{exc}", flush=True)
        # Freeze local producers first; STOP uses an already-connected independent SSH channel.
        signal_child(signal.SIGSTOP)
        if guard:
            try:
                send("STOP")
            except (OSError, ValueError):
                print("停止通道不可用；请立即使用现场急停。", flush=True)
        signal_child(signal.SIGINT)
        signal_child(signal.SIGCONT)
        return 130 if interrupted.is_set() else 1
    finally:
        if guard:
            try:
                guard.stdin.close()  # EOF also requests stop while armed.
                guard.wait(timeout=8)
            except (OSError, subprocess.TimeoutExpired):
                print("未收到停止通道退出确认；请使用现场急停。", flush=True)
            # Reader may still be draining the final line.
            time.sleep(0.1)
        if stopping:
            receipts = [
                json.loads(x.split("=", 1)[1]) for x in events if x.startswith("STOP_RESULT=")
            ]
            verified = bool(receipts and receipts[-1].get("stopped_feedback_verified"))
            print(
                "机器人反馈已确认停止。" if verified else "尚未确认机器人停止，请使用现场急停。",
                flush=True,
            )
        if child:
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                print("日志清理未结束；机器人停止结果见上方。", flush=True)
        if events:
            output.mkdir(parents=True, exist_ok=True)
            (output / "operator_stop.log").write_text("\n".join(events) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
