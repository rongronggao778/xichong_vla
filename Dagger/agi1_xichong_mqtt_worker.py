#!/usr/bin/env python3
"""Resident-model MQTT worker for AGI1 milling/punch placement."""

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import queue
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid

import paho.mqtt.client as mqtt


HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
sys.path.insert(0, str(RUNTIME))

CONFIG = HERE / "config.json"
PROFILE = HERE / "profile_h4x2.json"
RUNNER = HERE / "run_agi1_inference_h4x2.sh"
TASK_RUNNER = HERE / "run_agi1_mqtt_task.py"
STATE_DIR = HERE / "mqtt_tasks"
POLICY_LOG = STATE_DIR / "resident_policy.log"
ROBOT_BRIDGE_LOG = STATE_DIR / "resident_robot_bridge.log"
RUNTIME_STATE = STATE_DIR / "resident_runtime.json"

REQUEST_TOPIC = "/wxf/agi1/xichong-dagger/request"
STATUS_TOPIC = "/wxf/agi1/xichong-dagger/status"
AVAILABILITY_TOPIC = "/wxf/agi1/xichong-dagger/availability"
RUNTIME_VARIANT = "dagger_agi1_20261201"
# Share the existing ownership inode, so old and test Workers cannot race.
WORKER_LOCK = Path('/home/minth/xichong_agi1_model_1030_local/app/mqtt_tasks/worker.lock')
PLANNER_RECORD = {}
ROBOT = "AGI1"
ROBOT_ID = "G2A0104C300331"
ROBOT_SSH = "agi@10.42.1.101"
HORIZON_PROFILE = "H4_x2"
MODEL_ACTIONS_PER_WINDOW = 4
CONTROL_SAMPLES_PER_ACTION = 2


@dataclass
class ExecutionSlot:
    """One PREPARE-scoped executor/client pair waiting behind a START gate."""

    slot_id: str
    process: subprocess.Popen
    log_path: Path
    log_stream: object
    prepared_path: Path
    activation_path: Path
    completion_path: Path
    remote_run: Path
    ready_at: float


def save_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def acquire_worker_lock(path: Path):
    """Keep one inode; a competing startup never truncates or replaces it."""
    lock = path.open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    except BaseException:
        lock.close()
        raise
    try:
        lock.seek(0)
        lock.truncate()
        json.dump({"worker_pid": os.getpid(), "worker_script": str(HERE / "agi1_xichong_mqtt_worker.py")}, lock)
        lock.write("\n")
        lock.flush()
    except BaseException:
        lock.close()
        raise
    return lock


def report_existing_worker(lock_path: Path, state_path: Path) -> None:
    recorded_pid = None
    for path in (lock_path, state_path):
        try:
            value = json.loads(path.read_text())
            pid = value.get("worker_pid") if isinstance(value, dict) else None
            if type(pid) is int and pid > 1:
                recorded_pid = pid
                break
        except (OSError, ValueError):
            continue
    detail = f"（运行记录 PID={recorded_pid}）" if recorded_pid else ""
    print(
        f"已有新版 xichong Worker 持有运行锁{detail}，本次未重复启动。\n"
        "现有进程保持运行；无需删除 worker.lock。锁冲突不代表模型加载失败，"
        "请核对现有 Worker 的 READY 状态。",
        flush=True,
    )


def read_fast_completion(
    path: Path, *, task_id=None, model_identity=None, execution_slot_id=None
) -> dict:
    value = json.loads(path.read_text())
    if (
        not isinstance(value, dict)
        or value.get("task_completed") is not True
        or not str(value.get("status", "")).startswith("PASS_")
        or value.get("acknowledgement") != "endpoint_verified_watchdog_clear_gdk_released"
    ):
        raise RuntimeError("invalid AGI1 fast-completion proof")
    if task_id is not None:
        if not isinstance(model_identity, dict) or not execution_slot_id:
            raise RuntimeError("completion proof validator requires task, checkpoint and execution slot")
        if (
            value.get("task_id") != task_id
            or value.get("checkpoint_identity") != model_identity
            or value.get("execution_slot_id") != execution_slot_id
        ):
            raise RuntimeError("completion proof belongs to another task, checkpoint or execution slot")
    return value


def terminal_task_status(return_code, completion_proof):
    """A clean process exit is never a substitute for verified task completion."""
    return "DONE" if completion_proof is not None else "FAILED"


def read_execution_failure_details(log_path: Path) -> dict:
    """Expose the collected executor cause instead of only a launcher exit code."""
    try:
        text = log_path.read_text(errors="replace")[-262144:]
    except OSError:
        return {}
    summary = None
    decoder = json.JSONDecoder()
    for match in re.finditer(r"(?m)^\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(value, dict) and value.get("mode") == "continuous" and "status" in value:
            summary = value
    if summary is None:
        return {}
    cause = summary.get("robot_error") or summary.get("client_error")
    if not cause and summary.get("errors"):
        cause = "; ".join(str(error) for error in summary["errors"])
    return {
        key: value for key, value in dict(
            inference_status=summary.get("status"),
            inference_error=cause,
            failure_phase=summary.get("failure_phase"),
            completed_windows=summary.get("completed_windows"),
        ).items() if value is not None
    }


def validate_autonomous_prestart(info: dict) -> dict:
    """Require the inactive, result-free executor state expected before START."""
    if (
        not isinstance(info, dict)
        or info.get("status") != "PREWARMED"
        or info.get("ready") is not False
        or "result" in info
    ):
        raise RuntimeError("prewarmed executor health check failed")
    return info


def require_free_local_ports(ports: tuple[int, ...], owner: str) -> None:
    """Reject a false startup against tunnels/services left by an older worker."""
    occupied = []
    sockets = []
    try:
        for port in ports:
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(probe)
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                occupied.append(port)
    finally:
        for probe in sockets:
            probe.close()
    if occupied:
        raise RuntimeError(
            f"cannot start {owner}: local port(s) already in use: {occupied}; "
            "an older worker runtime may still be alive"
        )


def stop_recorded_process(pid: int, required_tokens: tuple[str, ...], timeout_s: float = 10) -> None:
    """Stop only a process whose current command still matches our saved identity."""
    command_path = Path(f"/proc/{pid}/cmdline")
    if not command_path.exists():
        return
    command = command_path.read_bytes().replace(b"\0", b" ").decode(errors="replace")
    if not all(token in command for token in required_tokens):
        raise RuntimeError(f"refusing to stop PID {pid}: saved runtime identity changed")
    group = os.getpgid(pid)
    if group == os.getpgrp():
        raise RuntimeError(f"refusing to signal worker process group for PID {pid}")
    os.killpg(group, signal.SIGINT)
    deadline = time.monotonic() + timeout_s
    while command_path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    if command_path.exists():
        os.killpg(group, signal.SIGTERM)
        deadline = time.monotonic() + 5
        while command_path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        if command_path.exists():
            raise RuntimeError(f"recorded runtime PID {pid} did not exit after SIGTERM")


def recorded_policy_tokens(pid: int, record: dict, config: dict) -> tuple[str, ...]:
    """Recover the old checkpoint from an exactly identified policy command."""
    command_path = Path(f"/proc/{pid}/cmdline")
    if not command_path.exists():
        return ()
    command = command_path.read_bytes().decode(errors="replace").rstrip("\0").split("\0")
    scripts = {
        str(RUNTIME / "gr00t/eval/run_gr00t_server.py"),
        str((RUNTIME / "gr00t/eval/run_gr00t_server.py").resolve()),
        str(RUNTIME / "agibot/scripts/run_agi1_policy_server.py"),
    }
    script = command[1] if len(command) > 1 and command[1] in scripts else None
    try:
        if command.count("--model-path") != 1 or command.count("--port") != 1:
            raise ValueError("ambiguous policy arguments")
        model_path = command[command.index("--model-path") + 1]
        port = command[command.index("--port") + 1]
    except (ValueError, IndexError) as error:
        raise RuntimeError(f"refusing to stop PID {pid}: missing policy command identity") from error
    identity = record.get("policy_identity", {})
    expected_port = identity.get("policy_port", config["policy_port"])
    if (
        not Path(command[0]).name.startswith("python")
        or script is None
        or port != str(expected_port)
    ):
        raise RuntimeError(f"refusing to stop PID {pid}: saved policy command identity changed")
    if identity.get("model_path") is not None and (
        Path(model_path).resolve() != Path(identity["model_path"]).resolve()
    ):
        raise RuntimeError(f"refusing to stop PID {pid}: saved checkpoint identity changed")
    # Legacy records omitted the model path. Only the exact AGI1 server script
    # and exact policy port above may supply that missing historical identity.
    return script, model_path, port


def cleanup_recorded_runtime(config: dict) -> None:
    """Recover children orphaned by a previous abnormal worker termination."""
    if not RUNTIME_STATE.exists():
        return
    record = json.loads(RUNTIME_STATE.read_text())
    if record.get("robot_id") != ROBOT_ID:
        raise RuntimeError("saved resident runtime belongs to another robot")
    from agibot.scripts import run_agi2_groot as launcher

    deploy_root = Path(config["robot_deploy_root"])
    for value in record.get("remote_runs", {}).values():
        remote_run = Path(value)
        if remote_run.parent.parent != deploy_root or remote_run.parent.name not in (
            "resident",
            "runs",
        ):
            raise RuntimeError("saved remote runtime is outside the AGI1 deployment root")
        launcher.remote(
            config,
            ["python3", "-c", launcher.STOP, str(remote_run)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    processes = record.get("processes", {})
    identities = {
        "execution_slot": (str(TASK_RUNNER),),
        "robot_bridge": (
            "ssh",
            f"{config['observation_tunnel_port']}:127.0.0.1:19103",
            f"{config['executor_tunnel_port']}:127.0.0.1:9107",
            config["robot_ssh"],
        ),
    }
    planner_record = record.get('planner_service') or {}
    if planner_record:
        script = Path(planner_record['script'])
        if script.parent.parent != deploy_root / 'releases' or script.name != 'g2_faststart_planner_service.py':
            raise RuntimeError('saved planner is outside this test deployment')
        identities['planner_service'] = ('ssh', config['robot_ssh'], str(script), '--owner-stdin')
    for name in ("execution_slot", "robot_bridge", "policy", "planner_service"):
        pid = processes.get(name)
        if isinstance(pid, int) and pid > 1:
            tokens = (
                recorded_policy_tokens(pid, record, config)
                if name == "policy"
                else identities[name]
            )
            if tokens:
                stop_recorded_process(pid, tokens)
    RUNTIME_STATE.unlink(missing_ok=True)


def save_runtime_state(
    policy_process, robot_bridge_process, robot_bridge_run, execution_slot, *, config: dict
) -> None:
    processes = {}
    if policy_process is not None:
        processes["policy"] = policy_process.pid
    if robot_bridge_process is not None:
        processes["robot_bridge"] = robot_bridge_process.pid
    if execution_slot is not None:
        processes["execution_slot"] = execution_slot.process.pid
    if PLANNER_RECORD:
        processes['planner_service'] = PLANNER_RECORD['ssh_pid']
    remote_runs = {}
    if robot_bridge_run is not None:
        remote_runs["robot_bridge"] = str(robot_bridge_run)
    if execution_slot is not None:
        remote_runs["execution_slot"] = str(execution_slot.remote_run)
    save_json(
        RUNTIME_STATE,
        {
            "worker_pid": os.getpid(),
            "robot_id": ROBOT_ID,
            "policy_identity": {
                "model_path": str(Path(config["model_path"]).resolve()),
                "policy_port": config["policy_port"],
            },
            "processes": processes,
            "remote_runs": remote_runs,
            "planner_service": dict(PLANNER_RECORD),
            "runtime_variant": RUNTIME_VARIANT,
        },
    )


def static_checks() -> tuple[dict, dict]:
    if not RUNNER.is_file() or not TASK_RUNNER.is_file():
        raise RuntimeError("AGI1 direct or MQTT task runner is missing")
    config = json.loads(CONFIG.read_text())
    profile = json.loads(PROFILE.read_text())
    if config.get("robot_ssh") != ROBOT_SSH or config.get("robot_id") != ROBOT_ID:
        raise RuntimeError("AGI1 configuration points to an unexpected robot")
    if config.get("execution_enabled") is not True:
        raise RuntimeError("AGI1 full execution is disabled")
    if profile.get("robot_id") != ROBOT_ID:
        raise RuntimeError("AGI1 profile identity mismatch")
    if profile.get("station_reference_status") != "verified_current_station":
        raise RuntimeError("AGI1 station reference is not verified")
    if not profile.get("coupled_workflow"):
        raise RuntimeError("AGI1 placement/release/return workflow is not enabled")
    autonomous_switches = (
        "operator_placement_confirmation",
        "reobserve_each_release_action",
        "reobserve_before_predicted_release",
    )
    if any(key in profile and profile[key] is not False for key in autonomous_switches):
        raise RuntimeError(
            "AGI1 model-1017 autonomous inference requires operator and release-reobservation gates disabled"
        )
    if (
        profile.get("horizon_profile") != HORIZON_PROFILE
        or profile.get("max_actions") != MODEL_ACTIONS_PER_WINDOW
        or profile.get("interpolation_substeps_per_model_action") != CONTROL_SAMPLES_PER_ACTION
        or profile.get("interpolation_control_period_s") != 0.1
        or profile.get("stationary_settle_ms") != 200
        or profile.get("max_observation_age_ms") != 750
        or profile.get("max_planning_ms") != 500
        or profile.get("execution_strategy") != "strict_fresh"
    ):
        raise RuntimeError("AGI1 MQTT worker requires the existing H4x2 inference profile")
    launcher = RUNTIME / "agibot/scripts/run_agi2_groot.py"
    launcher_text = launcher.read_text()
    if "AGI1_EXTERNAL_POLICY" not in launcher_text:
        raise RuntimeError("resident-policy launcher support is missing")
    if "AGI1_RESIDENT_ROBOT_BRIDGE" not in launcher_text:
        raise RuntimeError("resident robot bridge launcher support is missing")
    return config, profile


def require_current_model(config: dict, loaded_identity: dict) -> None:
    """A resident model cannot silently follow a changed checkpoint on disk."""
    from agibot.tools.g2_xichong_policy_identity import checkpoint_identity

    current = json.loads(CONFIG.read_text())
    if (
        current.get("policy_port") != config["policy_port"]
        or checkpoint_identity(current["model_path"]) != loaded_identity
    ):
        raise RuntimeError("AGI1 checkpoint configuration changed; restart the MQTT worker")


def prepare_resident_release(config: dict) -> tuple[Path, float]:
    """Deploy the exact coupled-workflow release once, before advertising READY."""
    from agibot.scripts import run_agi2_groot as launcher

    launcher.ROBOT_FILES["continuous_profile.json"] = PROFILE
    started = time.monotonic()
    bundle, _manifest, version = launcher.make_bundle(config)
    release = Path(config["robot_deploy_root"]) / "releases" / version
    launcher.remote(
        config,
        ["python3", "-c", launcher.INSTALL, str(release)],
        input=bundle,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
    )
    return release, time.monotonic() - started


def start_policy(config: dict):
    from agibot.scripts.run_agi2_groot import verify_accelerator
    from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract
    from agibot.tools.g2_xichong_policy_identity import validate_resident_policy
    from gr00t.policy.server_client import PolicyClient

    require_free_local_ports((config["policy_port"],), "resident policy server")
    verify_accelerator(config["device"])
    contract = XichongPolicyContract()
    contract.validate_checkpoint(Path(config["model_path"]))
    command = [
        sys.executable,
        str(RUNTIME / "agibot/scripts/run_agi1_policy_server.py"),
        "--model-path",
        config["model_path"],
        "--embodiment-tag",
        "NEW_EMBODIMENT",
        "--device",
        config["device"],
        "--host",
        "127.0.0.1",
        "--port",
        str(config["policy_port"]),
    ]
    policy_log = POLICY_LOG.open("a", buffering=1)
    process = None
    try:
        process = subprocess.Popen(
            command,
            cwd=RUNTIME,
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "NO_ALBUMENTATIONS_UPDATE": "1",
                "PYTHONUNBUFFERED": "1",
            },
            stdout=policy_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        # Record ownership before loading/warmup can be interrupted. A later
        # startup can then recover the child even after an uncatchable exit.
        save_runtime_state(process, None, None, None, config=config)
        deadline = time.monotonic() + 120
        while True:
            if process.poll() is not None:
                raise RuntimeError(
                    f"resident model server exited ({process.returncode}); see {POLICY_LOG}"
                )
            try:
                with PolicyClient("127.0.0.1", config["policy_port"], timeout_ms=500) as policy:
                    if policy.ping():
                        contract.validate_modality(policy.get_modality_config())
                        validate_resident_policy(policy, config["model_path"])
                        from g2_xichong_policy_warmup import warm_resident_policy

                        warmup = warm_resident_policy(config, contract=contract)
                        save_json(STATE_DIR / "resident_policy_warmup.json", warmup)
                        print("AGI1 policy warmed before READY: " + json.dumps(warmup, ensure_ascii=False), flush=True)
                        return process, policy_log
            except (OSError, TimeoutError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("resident model startup deadline")
            time.sleep(0.2)
    except BaseException:
        try:
            stop_policy_process(process)
        finally:
            policy_log.close()
        raise


def start_resident_robot_bridge(config: dict, release: Path):
    """Start the PREPARE-scoped observation bridge and both SSH forwards."""
    from agibot.scripts import run_agi2_groot as launcher
    from agibot.tools.g2_groot_live_observation_client import get_bridge_info
    from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract

    require_free_local_ports(
        (config["observation_tunnel_port"], config["executor_tunnel_port"]),
        "resident robot SSH tunnels",
    )
    remote_run = (
        Path(config["robot_deploy_root"])
        / "resident"
        / ("worker_observation_" + uuid.uuid4().hex[:12])
    )
    command = launcher.ssh_base(config) + [
        "-o",
        "ExitOnForwardFailure=yes",
        "-L",
        f"{config['observation_tunnel_port']}:127.0.0.1:19103",
        "-L",
        f"{config['executor_tunnel_port']}:127.0.0.1:9107",
        config["robot_ssh"],
        shlex.join(
            [
                "bash",
                str(release / "robot_boot.sh"),
                "serve",
                "--mode",
                "preview",
                "--resident-observation",
                "--run",
                str(remote_run),
            ]
        ),
    ]
    bridge_log = ROBOT_BRIDGE_LOG.open("a", buffering=1)
    process = subprocess.Popen(
        command,
        cwd=HERE,
        stdout=bridge_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    contract = XichongPolicyContract()
    deadline = time.monotonic() + 40
    try:
        while True:
            if process.poll() is not None:
                raise RuntimeError(
                    f"resident robot observation bridge exited ({process.returncode}); "
                    f"see {ROBOT_BRIDGE_LOG}"
                )
            try:
                contract.validate_bridge(
                    get_bridge_info("127.0.0.1", config["observation_tunnel_port"], timeout_s=1)
                )
                return process, bridge_log, remote_run
            except (OSError, TimeoutError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("resident observation bridge startup deadline")
            time.sleep(0.2)
    except BaseException:
        stop_process_group(process, timeout=10)
        bridge_log.close()
        raise


def check_resident_robot_bridge(config: dict, process) -> None:
    from agibot.tools.g2_groot_live_observation_client import get_bridge_info
    from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract

    if process is None or process.poll() is not None:
        raise RuntimeError("resident robot observation bridge exited; restart worker")
    XichongPolicyContract().validate_bridge(
        get_bridge_info("127.0.0.1", config["observation_tunnel_port"], timeout_s=1)
    )


def stop_resident_robot_bridge(config: dict, process, remote_run: Path | None) -> None:
    from agibot.scripts import run_agi2_groot as launcher

    errors = []
    if remote_run is not None:
        try:
            launcher.remote(
                config,
                ["python3", "-c", launcher.STOP, str(remote_run)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError) as error:
            errors.append(f"remote observation stop: {error}")
    try:
        stop_process_group(process, timeout=35)
    except Exception as error:
        errors.append(f"local observation stop: {error}")
    if errors:
        raise RuntimeError("; ".join(errors))


def stop_policy_process(process):
    """Reap our local model-only child even if its inference loop ignores SIGINT."""
    if process is None or process.poll() is not None:
        return
    for sig, timeout in ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            process.wait(timeout=5)
            return
        try:
            process.wait(timeout=timeout)
            return
        except subprocess.TimeoutExpired:
            pass
    raise RuntimeError(f"local policy PID {process.pid} could not be stopped")


def stop_process_group(process, timeout=20):
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=timeout)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)


def start_execution_slot(
    config: dict, release: Path, timeout_s: float = 60, *, task_id=None, model_identity=None
) -> ExecutionSlot:
    """Prewarm the robot executor and policy client during PREPARE.

    The model server and observation bridge are owned separately by the worker.
    This slot starts the remaining per-run processes and holds them behind the
    no-motion gate. The controller is checked only after START, once upstream
    WBC activity has finished.
    """
    slot_id = uuid.uuid4().hex[:12]
    prefix = STATE_DIR / f"resident_execution_{slot_id}"
    prepared_path = prefix.with_suffix(".prepared")
    activation_path = prefix.with_suffix(".start")
    completion_path = prefix.with_suffix(".completed")
    log_path = prefix.with_suffix(".log")
    for path in (prepared_path, activation_path, completion_path):
        path.unlink(missing_ok=True)
    env = {
        **os.environ,
        "AGI1_EXTERNAL_POLICY": "1",
        "AGI1_RESIDENT_RELEASE": str(release),
        "AGI1_RESIDENT_ROBOT_BRIDGE": "1",
        "AGI1_CONTROLLER_PREPARED": "1",
        "AGI1_CONTINUOUS_PROFILE_OVERRIDE": str(PROFILE),
        "AGI1_FAST_COMPLETION": "1",
        "AGI1_PREPARED_FILE": str(prepared_path),
        "AGI1_ACTIVATION_FILE": str(activation_path),
        "AGI1_COMPLETION_FILE": str(completion_path),
        "AGI1_EXECUTION_SLOT_ID": slot_id,
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    if task_id is not None:
        if not isinstance(model_identity, dict):
            raise RuntimeError("autonomous task requires its checkpoint identity")
        env["AGI1_TASK_ID"] = task_id
        env["AGI1_CHECKPOINT_IDENTITY_JSON"] = json.dumps(model_identity, separators=(",", ":"))
    log_stream = log_path.open("w", buffering=1)
    process = subprocess.Popen(
        [sys.executable, "-u", str(TASK_RUNNER)],
        cwd=HERE,
        env=env,
        stdout=log_stream,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    started = time.monotonic()
    try:
        deadline = started + timeout_s
        while not prepared_path.exists():
            if process.poll() is not None:
                raise RuntimeError(
                    f"resident executor/client prewarm exited with code {process.returncode}; "
                    f"see {log_path}"
                )
            if time.monotonic() > deadline:
                raise TimeoutError("resident executor/client prewarm deadline")
            time.sleep(0.05)
        proof = json.loads(prepared_path.read_text())
        if proof.get("status") != "PREPARED" or not proof.get("remote_run"):
            raise RuntimeError("invalid resident executor/client PREPARED proof")
        return ExecutionSlot(
            slot_id=slot_id,
            process=process,
            log_path=log_path,
            log_stream=log_stream,
            prepared_path=prepared_path,
            activation_path=activation_path,
            completion_path=completion_path,
            remote_run=Path(proof["remote_run"]),
            ready_at=time.monotonic(),
        )
    except BaseException:
        stop_process_group(process)
        log_stream.close()
        for path in (prepared_path, activation_path, completion_path):
            path.unlink(missing_ok=True)
        raise


def bind_execution_slot_log(slot: ExecutionSlot, task_log_path: Path) -> None:
    """Expose the live standby log under the task id without restarting it."""
    task_log_path.unlink(missing_ok=True)
    os.link(slot.log_path, task_log_path)


def stop_execution_slot(config: dict, slot: ExecutionSlot | None) -> None:
    if slot is None:
        return
    from agibot.scripts import run_agi2_groot as launcher

    errors = []
    try:
        stop_process_group(slot.process)
    except Exception as error:
        errors.append(f"local execution stop: {error}")
    try:
        launcher.remote(
            config,
            ["python3", "-c", launcher.STOP, str(slot.remote_run)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as error:
        errors.append(f"remote execution stop: {error}")
    finally:
        slot.log_stream.close()
        for path in (slot.prepared_path, slot.activation_path, slot.completion_path):
            path.unlink(missing_ok=True)
    if errors:
        raise RuntimeError("; ".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--broker", default="10.42.1.101")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument(
        "--check-only", action="store_true", help="Static checks only; no GPU, MQTT or robot"
    )
    args = parser.parse_args()
    config, _profile = static_checks()
    if args.check_only:
        print(
            "AGI1 dagger_agi1_20261201 Worker static checks passed; no GPU, broker or robot connection opened."
        )
        return

    from agibot.tools.g2_xichong_policy_identity import checkpoint_identity
    from agibot.tools.g2_executor_client import PersistentExecutorClient

    loaded_identity = checkpoint_identity(config["model_path"])
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    lock = acquire_worker_lock(WORKER_LOCK)
    if lock is None:
        report_existing_worker(WORKER_LOCK, RUNTIME_STATE)
        return
    try:
        cleanup_recorded_runtime(config)
        # Another tree can have its own lock but use this same MQTT client ID.
        # Reject its occupied model port before connecting and displacing it.
        require_free_local_ports((config["policy_port"],), "AGI1 worker policy ownership")
    except BaseException:
        lock.close()
        raise
    executor_control = PersistentExecutorClient(config["executor_tunnel_port"], timeout_s=1.0)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGHUP, stop)
    requests = queue.Queue()
    connected = threading.Event()
    subscribed = threading.Event()
    model_ready = threading.Event()
    active_task = [None]
    task_process = [None]
    start_requested = threading.Event()
    start_received_at = [None]
    cancel_requested = threading.Event()

    def availability(status):
        if status == 'READY' and (STATE_DIR / 'dagger_session_latched.json').exists():
            status = 'DAGGER_LOCKED'
        return client.publish(
            AVAILABILITY_TOPIC,
            json.dumps(
                {
                    "status": status,
                    "robot": ROBOT,
                    "robot_id": ROBOT_ID,
                    "model_loaded": model_ready.is_set(),
                    "runtime_variant": RUNTIME_VARIANT,
                    "model_path": loaded_identity["model_path"],
                    "checkpoint_identity": loaded_identity,
                    "execution_mode": "resident_model_prepare_gated_robot_runtime",
                    "inference_profile": HORIZON_PROFILE,
                    "model_actions_per_window": MODEL_ACTIONS_PER_WINDOW,
                    "control_samples_per_action": CONTROL_SAMPLES_PER_ACTION,
                }
            ),
            qos=1,
            retain=True,
        )

    def on_connect(client, _userdata, _flags, reason_code, _properties):
        if reason_code == 0:
            connected.set()
            client.subscribe(REQUEST_TOPIC, qos=1)

    def on_subscribe(_client, _userdata, _mid, reason_codes, _properties):
        if all(not code.is_failure for code in reason_codes):
            subscribed.set()
            availability("READY" if model_ready.is_set() else "LOADING")

    def on_disconnect(_client, _userdata, _flags, _reason_code, _properties):
        connected.clear()
        subscribed.clear()

    def publish(task_id, status, **extra):
        message = {
            "task_id": task_id,
            "status": status,
            "robot": ROBOT,
            "robot_id": ROBOT_ID,
            "inference_profile": HORIZON_PROFILE,
            "runtime_variant": RUNTIME_VARIANT,
            **extra,
        }
        delivery = client.publish(STATUS_TOPIC, json.dumps(message, ensure_ascii=False), qos=1)
        delivery.wait_for_publish(timeout=10)
        if not delivery.is_published():
            raise ConnectionError("MQTT status publish timed out")

    def on_message(_client, _userdata, message):
        if message.retain:
            return
        try:
            payload = json.loads(message.payload)
            task_id = payload["task_id"]
            valid_task_id = (
                isinstance(task_id, str)
                and 1 <= len(task_id) <= 100
                and all(c.isascii() and (c.isalnum() or c in "-_") for c in task_id)
            )
            command = payload.get("cmd")
            if (STATE_DIR / 'dagger_session_latched.json').exists():
                return
            if (
                command not in ("PREPARE", "START", "CANCEL")
                or payload.get("robot") != ROBOT
                or payload.get("robot_id") != ROBOT_ID
                or payload.get("scene") != "xichong_place"
                or payload.get("runtime_variant") != RUNTIME_VARIANT
                or not valid_task_id
            ):
                return
            if command == "CANCEL":
                if active_task[0] == task_id:
                    cancel_requested.set()
                return
            try:
                require_current_model(config, loaded_identity)
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                model_ready.clear()
                publish(task_id, "FAILED", error=str(error))
                availability("OFFLINE")
                return
            if not model_ready.is_set():
                publish(task_id, "FAILED", error="resident model not ready")
                return
            if active_task[0] is not None:
                if active_task[0] != task_id:
                    publish(task_id, "BUSY", error=f"active task: {active_task[0]}")
                elif command == "START":
                    start_received_at[0] = time.monotonic()
                    start_requested.set()
                return
            active_task[0] = task_id
            start_requested.clear()
            start_received_at[0] = None
            cancel_requested.clear()
            if command == "START":
                # Backward-compatible path: prepare first, then activate as
                # soon as the passive robot services report PREPARED.
                start_received_at[0] = time.monotonic()
                start_requested.set()
            requests.put((task_id, time.monotonic()))
        except (KeyError, TypeError, ValueError):
            return

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="agi1_xichong_faststart_worker")
    client.will_set(
        AVAILABILITY_TOPIC,
        json.dumps(
            {
                "status": "OFFLINE",
                "robot": ROBOT,
                "robot_id": ROBOT_ID,
                "model_loaded": False,
                "runtime_variant": RUNTIME_VARIANT,
                "inference_profile": HORIZON_PROFILE,
                "model_actions_per_window": MODEL_ACTIONS_PER_WINDOW,
                "control_samples_per_action": CONTROL_SAMPLES_PER_ACTION,
            }
        ),
        qos=1,
        retain=True,
    )
    client.on_connect = on_connect
    client.on_subscribe = on_subscribe
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    policy_process = None
    policy_log = None
    robot_bridge_process = None
    robot_bridge_log = None
    robot_bridge_run = None
    execution_slot = None
    planner_owner = None
    from faststart_runtime import start_planner_service, stop_planner_service, prepare_prewarmed_controller
    try:
        client.connect(args.broker, args.port, keepalive=30)
        client.loop_start()
        if not subscribed.wait(10):
            raise ConnectionError("MQTT request subscription timed out")
        availability("LOADING")
        print(
            "Loading and warming resident AGI1 Xichong model; no robot motion is sent.", flush=True
        )
        started = time.monotonic()
        policy_process, policy_log = start_policy(config)
        save_runtime_state(
            policy_process, robot_bridge_process, robot_bridge_run, execution_slot, config=config
        )
        resident_release, release_prepare_s = prepare_resident_release(config)
        planner_owner = start_planner_service(config, resident_release, STATE_DIR / 'planner_service.log')
        PLANNER_RECORD.update(planner_owner.identity)
        save_json(STATE_DIR / 'planner_service_ready.json', PLANNER_RECORD)
        save_runtime_state(policy_process, robot_bridge_process, robot_bridge_run, execution_slot, config=config)
        if policy_process.poll() is not None or planner_owner.process.poll() is not None:
            raise RuntimeError("resident model or pure-compute planner exited before READY")
        model_ready.set()
        delivery = availability("READY")
        delivery.wait_for_publish(timeout=10)
        if not delivery.is_published():
            raise ConnectionError("AGI1 READY publish timed out")
        print(
            f"AGI1 Xichong worker READY at {args.broker}:{args.port}; "
            f"BF16 model and pure-compute planner cache are resident; GDK/control services start on PREPARE. "
            f"Startup completed in "
            f"{time.monotonic() - started:.2f}s "
            f"(release deploy {release_prepare_s:.2f}s)",
            flush=True,
        )

        while True:
            require_current_model(config, loaded_identity)
            if planner_owner.process.poll() is not None:
                raise RuntimeError('pure-compute planner service exited; restart test Worker')
            try:
                task_id, received = requests.get(timeout=5)
            except queue.Empty:
                if policy_process.poll() is not None:
                    raise RuntimeError("resident model server exited while idle")
                continue
            if not subscribed.is_set():
                active_task[0] = None
                continue
            state_path = STATE_DIR / f"{task_id}.json"
            if state_path.exists():
                previous = json.loads(state_path.read_text())
                publish(
                    task_id,
                    "FAILED",
                    error=f"duplicate task; previous status={previous.get('status')}",
                )
                active_task[0] = None
                continue
            availability("BUSY")
            save_json(
                state_path,
                {
                    "task_id": task_id,
                    "status": "PREPARING",
                    "robot": ROBOT,
                    "robot_id": ROBOT_ID,
                    "inference_profile": HORIZON_PROFILE,
                },
            )
            publish(task_id, "ACCEPTED")
            publish(task_id, "PREPARING")
            task_log_path = STATE_DIR / f"{task_id}.log"
            task_started = time.monotonic()
            completion_proof = None
            preparation_timing = {}
            try:
                # Only the pure-compute planner is shared across tasks. GDK,
                # feedback, sender and watchdog keep their per-task lifecycle.
                phase_started = time.monotonic()
                robot_bridge_process, robot_bridge_log, robot_bridge_run = (
                    start_resident_robot_bridge(config, resident_release)
                )
                preparation_timing['observation_bridge'] = round(time.monotonic() - phase_started, 3)
                save_runtime_state(
                    policy_process, robot_bridge_process, robot_bridge_run, execution_slot, config=config
                )
                phase_started = time.monotonic()
                execution_slot = start_execution_slot(
                    config, resident_release, task_id=task_id, model_identity=loaded_identity
                )
                preparation_timing['executor_and_client'] = round(time.monotonic() - phase_started, 3)
                save_runtime_state(
                    policy_process, robot_bridge_process, robot_bridge_run, execution_slot, config=config
                )
                task_process[0] = execution_slot.process
                bind_execution_slot_log(execution_slot, task_log_path)
                if cancel_requested.is_set():
                    raise InterruptedError("task cancelled while preparing robot-side services")
                if execution_slot.process.poll() is not None:
                    raise RuntimeError(
                        "executor/client exited during PREPARE; "
                        f"see {execution_slot.log_path}"
                    )

                prepared_s = time.monotonic() - received
                save_json(
                    state_path,
                    {
                        "task_id": task_id,
                        "status": "PREPARED",
                        "robot": ROBOT,
                        "robot_id": ROBOT_ID,
                        "inference_profile": HORIZON_PROFILE,
                        "prepare_s": round(prepared_s, 3),
                        "robot_side_services_ready": True,
                        "motion_gate": "closed_until_start",
                    },
                )
                publish(
                    task_id,
                    "PREPARED",
                    prepare_s=round(prepared_s, 3),
                    robot_side_services_ready=True,
                    motion_gate="closed_until_start",
                )
                start_deadline = time.monotonic() + 600
                while not start_requested.is_set():
                    if cancel_requested.is_set():
                        raise InterruptedError("task cancelled before START")
                    if planner_owner.process.poll() is not None:
                        raise RuntimeError("pure-compute planner service exited before START")
                    if execution_slot.process.poll() is not None:
                        raise RuntimeError(
                            "resident executor/client exited while waiting for START; "
                            f"see {execution_slot.log_path}"
                        )
                    if robot_bridge_process.poll() is not None:
                        raise RuntimeError("robot observation bridge exited before START")
                    if time.monotonic() > start_deadline:
                        raise TimeoutError("START did not arrive after PREPARE")
                    time.sleep(0.05)

                # The upstream WBC sequence has now finished.  Only at START
                # may the inference path inspect/prepare position control and
                # arm the executor that can command the arms.
                require_current_model(config, loaded_identity)
                if planner_owner.process.poll() is not None:
                    raise RuntimeError("pure-compute planner service exited before START")
                start_preflight_started = time.monotonic()
                _prepare_report = prepare_prewarmed_controller(config)
                start_preflight_s = time.monotonic() - start_preflight_started
                save_json(STATE_DIR / (task_id + '.start_check.json'), _prepare_report)
                if cancel_requested.is_set():
                    raise InterruptedError("task cancelled during START controller check")
                # Idle GPU clocks/caches can make a later task cold again.
                # Warm from recorded inputs before capturing the first
                # actionable scene. No output from this call reaches the robot.
                from g2_xichong_policy_warmup import warm_resident_policy

                task_warmup_started = time.monotonic()
                task_warmup = warm_resident_policy(config)
                model_warmup_s = time.monotonic() - task_warmup_started
                if task_warmup["checkpoint_identity"] != loaded_identity:
                    raise RuntimeError("START warmup checkpoint identity mismatch")
                save_json(
                    STATE_DIR / ("resident_execution_" + execution_slot.slot_id + ".policy_warmup.json"),
                    {**task_warmup, "task_id": task_id},
                )
                require_current_model(config, loaded_identity)
                if cancel_requested.is_set():
                    raise InterruptedError("task cancelled during START model warmup")
                # Establish the supervisor's read-only health channel before
                # the actionable image is captured.
                prestart_executor_info = executor_control.request({"op": "info", "compact": True})
                validate_autonomous_prestart(prestart_executor_info)
                execution_slot.activation_path.write_text("START\n")
                activated_at = time.monotonic()
                start_command_to_activation_s = (
                    activated_at - start_received_at[0]
                    if start_received_at[0] is not None
                    else None
                )
                publish(
                    task_id,
                    "RUNNING",
                    prepare_s=round(prepared_s, 3),
                    start_preflight_s=round(start_preflight_s, 3),
                    model_warmup_s=round(model_warmup_s, 3),
                    start_command_to_activation_s=(
                        round(start_command_to_activation_s, 3)
                        if start_command_to_activation_s is not None
                        else None
                    ),
                )
                while execution_slot.process.poll() is None:
                    if cancel_requested.is_set():
                        raise InterruptedError("task cancelled while running")
                    if execution_slot.completion_path.exists() and completion_proof is None:
                        completion_proof = read_fast_completion(
                            execution_slot.completion_path,
                            task_id=task_id,
                            model_identity=loaded_identity,
                            execution_slot_id=execution_slot.slot_id,
                        )
                    time.sleep(0.02)
                return_code = execution_slot.process.returncode
                if completion_proof is None and execution_slot.completion_path.exists():
                    completion_proof = read_fast_completion(
                        execution_slot.completion_path,
                        task_id=task_id,
                        model_identity=loaded_identity,
                        execution_slot_id=execution_slot.slot_id,
                    )
                elapsed = time.monotonic() - received
                startup_s = task_started - received
                if completion_proof is not None:
                    status = terminal_task_status(return_code, completion_proof)
                    detail = {
                        "elapsed_s": round(elapsed, 3),
                        "queue_and_dispatch_s": round(startup_s, 3),
                        "prepare_s": round(prepared_s, 3),
                        "start_preflight_s": round(start_preflight_s, 3),
                        "model_warmup_s": round(model_warmup_s, 3),
                        "activation_to_execution_complete_s": round(
                            time.monotonic() - activated_at, 3
                        ),
                        "start_command_to_activation_s": (
                            round(start_command_to_activation_s, 3)
                            if start_command_to_activation_s is not None
                            else None
                        ),
                        "executor_status": completion_proof["status"],
                        "completed_windows": completion_proof.get("completed_windows", 0),
                        "log": str(task_log_path),
                        "execution_slot_id": execution_slot.slot_id,
                        "checkpoint_identity": loaded_identity,
                    }
                    if return_code != 0:
                        detail["cleanup_error"] = (
                            f"AGI1 cleanup exited with code {return_code} after verified DONE"
                        )
                else:
                    status = terminal_task_status(return_code, None)
                    detail = {
                        "elapsed_s": round(elapsed, 3),
                        "queue_and_dispatch_s": round(startup_s, 3),
                        "prepare_s": round(prepared_s, 3),
                        "start_preflight_s": round(start_preflight_s, 3),
                        "model_warmup_s": round(model_warmup_s, 3),
                        "error": (
                            "process exited without verified autonomous task completion"
                            if return_code == 0 else f"AGI1 inference exited with code {return_code}"
                        ),
                        "log": str(task_log_path),
                    }
                    failure = read_execution_failure_details(execution_slot.log_path)
                    detail.update(failure)
                    if failure.get("inference_error"):
                        detail["error"] += ": " + str(failure["inference_error"])
            except Exception as error:
                status = "CANCELLED" if isinstance(error, InterruptedError) else "FAILED"
                detail = {"error": f"{type(error).__name__}: {error}", "log": str(task_log_path)}
            finally:
                executor_control.close()
                cleanup_errors = []
                try:
                    stop_execution_slot(config, execution_slot)
                except Exception as error:
                    cleanup_errors.append(
                        f"execution cleanup: {type(error).__name__}: {error}"
                    )
                else:
                    execution_slot = None
                task_process[0] = None
                try:
                    stop_resident_robot_bridge(config, robot_bridge_process, robot_bridge_run)
                except Exception as error:
                    cleanup_errors.append(
                        f"observation cleanup: {type(error).__name__}: {error}"
                    )
                else:
                    robot_bridge_process = None
                    robot_bridge_run = None
                if robot_bridge_log is not None:
                    robot_bridge_log.close()
                robot_bridge_log = None
                save_runtime_state(
                    policy_process, robot_bridge_process, robot_bridge_run, execution_slot, config=config
                )

            if cleanup_errors:
                status = "FAILED"
                detail["cleanup_errors"] = cleanup_errors
                detail["robot_side_cleanup_complete"] = False
            else:
                detail["robot_side_cleanup_complete"] = True

            # Trial mode is one task per worker, including success/cancel/failure.
            # Prevent PLC or a delayed START from taking control back from VR.
            save_json(STATE_DIR / 'dagger_session_latched.json', {
                'task_id': task_id, 'status': status,
                'manual_restart_required': True, 'detail': detail})

            # DONE still follows complete release of task GDK/DDS, senders,
            # watchdogs and tunnels; the shared planner owns no robot control.
            detail['runtime_variant'] = RUNTIME_VARIANT
            detail['preparation_timing_s'] = preparation_timing
            save_json(
                state_path,
                {
                    "task_id": task_id,
                    "status": status,
                    "robot": ROBOT,
                    "robot_id": ROBOT_ID,
                    "inference_profile": HORIZON_PROFILE,
                    **detail,
                },
            )
            publish(task_id, status, **detail)
            active_task[0] = None
            if cleanup_errors:
                model_ready.clear()
                availability("OFFLINE")
                raise RuntimeError("robot-side cleanup incomplete; restart worker")
            if policy_process.poll() is not None:
                model_ready.clear()
                availability("OFFLINE")
                raise RuntimeError("resident model server exited; restart worker")
            if planner_owner.process.poll() is not None:
                model_ready.clear()
                availability("OFFLINE")
                raise RuntimeError("pure-compute planner service exited; restart test Worker")
            availability("DAGGER_LOCKED")
    except KeyboardInterrupt:
        print("AGI1 Xichong worker stopping; resident services will be released.", flush=True)
    finally:
        executor_control.close()
        model_ready.clear()
        final_cleanup_errors = []
        if connected.is_set():
            try:
                availability("OFFLINE").wait_for_publish(timeout=2)
            except (RuntimeError, ValueError):
                pass
        try:
            stop_execution_slot(config, execution_slot)
        except Exception as error:
            final_cleanup_errors.append(f"execution cleanup: {error}")
        client.disconnect()
        client.loop_stop()
        try:
            stop_resident_robot_bridge(config, robot_bridge_process, robot_bridge_run)
        except Exception as error:
            final_cleanup_errors.append(f"observation cleanup: {error}")
        if robot_bridge_log is not None:
            robot_bridge_log.close()
        try:
            stop_policy_process(policy_process)
        except Exception as error:
            final_cleanup_errors.append(f"policy cleanup: {error}")
        if policy_log is not None:
            policy_log.close()
        try:
            stop_planner_service(planner_owner)
        except Exception as error:
            final_cleanup_errors.append(f'pure-compute planner cleanup: {error}')
        else:
            PLANNER_RECORD.clear()
        if final_cleanup_errors:
            for error in final_cleanup_errors:
                print(f"AGI1 final cleanup warning: {error}", file=sys.stderr, flush=True)
        else:
            RUNTIME_STATE.unlink(missing_ok=True)
        lock.close()


if __name__ == "__main__":
    main()
