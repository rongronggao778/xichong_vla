#!/usr/bin/env python3
"""Manage only this session's processes; defaults to read-only observation."""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time


ROBOT_ID = "G2A0104C300331"
ROOT = Path(__file__).resolve().parent


def verify_bundle():
    if ROBOT_ID not in Path("/data/version/aid_info.yaml").read_text():
        raise RuntimeError("wrong robot identity")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if (
            Path(name).name != name
            or hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest
        ):
            raise RuntimeError("deployment hash mismatch: " + name)
    return manifest


def doctor():
    verify_bundle()
    modules = {}
    for name in ("agibot_gdk", "numpy", "scipy", "yaml", "pinocchio", "cv2"):
        module = importlib.import_module(name)
        modules[name] = str(getattr(module, "__file__", "built-in"))
    import agibot_gdk as g
    from g2_ptp_clock import PTPClock

    # GDK opens the device read/write even when only reading its clock.
    descriptor = os.open("/dev/ptp_xgi0", os.O_RDWR | os.O_CLOEXEC)
    os.close(descriptor)
    clock = PTPClock()
    try:
        age_clock = dict(domain=clock.domain, now_ns=clock.now_ns())
    finally:
        clock.close()
    for port in (19103, 9107):
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", port))
    api = getattr(g.Robot, "trajectory_tracking_control", None)
    if api is None:
        raise RuntimeError("required GDK trajectory API unavailable")
    for path in (
        "/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf",
        "/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/G2_t2_crsB_omnipicker.srdf",
        "/home/agi/app/bin/motion-control/configuration/robot/G2_t2_crsB/model/right_arm.yaml",
    ):
        if not Path(path).is_file():
            raise RuntimeError("missing robot model/config: " + path)
    result = dict(
        robot_id=ROBOT_ID,
        python=sys.version,
        modules=modules,
        clock=age_clock,
        trajectory_api_doc=api.__doc__,
        status="PASS_DEPENDENCIES",
        motor_commands_sent=0,
    )
    if g.gdk_init() != g.GDKRes.kSuccess:
        raise RuntimeError("read-only controller preflight initialization failed")
    try:
        robot = g.Robot()
        time.sleep(0.6)
        state = robot.get_motion_control_status()
        collision = robot.get_collision_detection_config()
        result["application_generation"] = str(Path("/data/logs/latest").resolve(strict=True))
        result["collision_protection"] = dict(
            enabled=bool(collision.is_enabled), sensitivity=int(collision.sensitivity)
        )
        result["controller_state"] = dict(
            mode=int(state.mode),
            control_mode=int(state.control_mode),
            error_code=int(state.error_code),
            error_msg=str(state.error_msg),
        )
    finally:
        g.gdk_release()
    print("DOCTOR=" + json.dumps(result), flush=True)


def serve(args):
    verify_bundle()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    children, logs = [], []
    stopping = False
    summary = dict(
        pid=os.getpid(),
        robot_id=ROBOT_ID,
        mode=args.mode,
        external_observation=bool(args.external_observation),
        children=[],
        errors=[],
    )

    def save():
        temporary = run / "runtime.tmp"
        temporary.write_text(json.dumps(summary, indent=2))
        temporary.replace(run / "runtime.json")

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, stop)

    def launch(name, command):
        log = (run / (name + ".log")).open("w")
        logs.append(log)
        env = dict(os.environ)
        if args.task_id:
            env["AGI1_TASK_ID"] = args.task_id
        if args.checkpoint_identity_json:
            env["AGI1_CHECKPOINT_IDENTITY_JSON"] = args.checkpoint_identity_json
        if name == "observation":
            env["GROOT_OBSERVATION_EVIDENCE_DIR"] = str(run / "observation_evidence")
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env
        )
        children.append((name, process))
        summary["children"].append(dict(name=name, pid=process.pid))
        save()

    try:
        if not args.external_observation:
            launch("observation", ["bash", str(ROOT / "start_agi2_contract_observation.sh")])
        if args.mode in ("shadow", "single", "continuous", "continuous-shadow"):
            continuous = args.mode.startswith("continuous")
            command = [
                sys.executable,
                str(
                    ROOT
                    / ("g2_groot_continuous.py" if continuous else "g2_groot_single_step_test.py")
                ),
                "--source-dir",
                str(ROOT),
                "--output",
                str(run / ("continuous" if continuous else "step")),
            ]
            if args.mode in ("single", "continuous"):
                command.append("--execute")
            launch("step", command)
        print("RUNTIME=" + json.dumps(summary), flush=True)
        deadline = (
            float("inf")
            if args.resident_observation or json.loads((ROOT / "continuous_profile.json").read_text()).get(
                "unlimited_stationary_wait"
            )
            else time.monotonic() + 600
        )
        observation = next((process for name, process in children if name == "observation"), None)
        while not stopping and time.monotonic() < deadline:
            if observation is not None and observation.poll() is not None:
                raise RuntimeError("observation bridge exited")
            time.sleep(0.1)
    except Exception as error:
        summary["errors"].append(str(error))
    finally:
        # Interrupt the executor's parent, which keeps its watchdog alive while
        # stopping. Never kill its whole process group or a system controller.
        for name, process in reversed(children):
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
                try:
                    process.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    summary["errors"].append(
                        f"{name} PID {process.pid} did not exit; no forced group kill"
                    )
            summary.setdefault("exit_codes", {})[name] = process.poll()
        summary["stopped"] = all(p.poll() is not None for _, p in children)
        save()
        for log in logs:
            log.close()
        print("STOPPED=" + json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("doctor", "serve"))
    parser.add_argument(
        "--mode",
        choices=("preview", "shadow", "single", "continuous", "continuous-shadow"),
        default="preview",
    )
    parser.add_argument("--run", type=Path)
    parser.add_argument("--task-id")
    parser.add_argument("--checkpoint-identity-json")
    parser.add_argument(
        "--resident-observation",
        action="store_true",
        help="Keep a preview observation bridge alive until the worker stops it",
    )
    parser.add_argument(
        "--external-observation",
        action="store_true",
        help="Reuse the worker-resident read-only observation bridge",
    )
    args = parser.parse_args()
    if args.operation == "doctor":
        doctor()
    else:
        if args.run is None:
            parser.error("serve requires --run")
        if args.resident_observation and args.mode != "preview":
            parser.error("--resident-observation requires --mode preview")
        serve(args)


if __name__ == "__main__":
    main()
