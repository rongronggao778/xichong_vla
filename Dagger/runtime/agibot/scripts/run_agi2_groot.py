#!/usr/bin/env python3
"""One entry point: official workstation GR00T + robot-local GDK. Default: preview."""

import argparse
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import tarfile
import time
import uuid


REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "agibot/deploy/agi2_groot_n17"
sys.path.insert(0, str(REPO))

ROBOT_FILES = {
    **{
        name: REPO / "agibot/robot" / name
        for name in (
            "g2_groot_right_observation_bridge.py",
            "start_agi2_contract_observation.sh",
            "g2_groot_single_step_test.py",
            "g2_groot_continuous.py",
            "g2_abs_joint_micro_test.py",
            "g2_groot_breakpoint_micro_test.py",
            "g2_prepare_xichong_agi1.py",
            "g2_faststart_preflight_gate.py",
            "g2_faststart_planner_service.py",
            "g2_ptp_clock.py",
            "dagger_takeover.py",
            "dagger_agi1.py",
        )
    },
    **{
        name: REPO / "agibot/tools" / name
        for name in (
            "g2_groot_live_observation_client.py",
            "g2_stationary_verification.py",
            "g2_abs_joint_packet.py",
            "g2_groot_window_core.py",
            "g2_single_step_contract.py",
            "g2_continuous_contract.py",
            "g2_gdk_coupled_packet.py",
            "g2_collision_config_reader.py",
            "replay_g2_joint_ik_offline.py",
            "g2_faststart_planner_client.py",
            "g2_groot_pinocchio_collision_check.py",
            "g2_operator_placement_gate.py",
        )
    },
    "initial_pose_reference.json": REPO.parent / "reference_poses/xichong_agi1_initial_pose.json",
    "robot_boot.sh": DEPLOY / "robot_boot.sh",
    "robot_runtime.py": DEPLOY / "robot_runtime.py",
    "continuous_profile.json": DEPLOY / "continuous_profile.json",
    "station_reference.json": DEPLOY / "station_reference.json",
}

INSTALL = r"""
import hashlib,io,json,sys,tarfile
from pathlib import Path
root=Path(sys.argv[1])
assert "G2A0104C300331" in Path("/data/version/aid_info.yaml").read_text(), "wrong robot"
files={}
with tarfile.open(fileobj=io.BytesIO(sys.stdin.buffer.read()),mode="r:gz") as archive:
 for member in archive.getmembers():
  assert member.isfile() and Path(member.name).name==member.name and member.name not in files
  files[member.name]=archive.extractfile(member).read()
manifest=json.loads(files["manifest.json"])
assert set(files)==set(manifest["files"])|{"manifest.json"}
for name,digest in manifest["files"].items():
 assert hashlib.sha256(files[name]).hexdigest()==digest
root.mkdir(parents=True,exist_ok=True)
for name,data in files.items():
 path=root/name
 if path.exists():
  assert not path.is_symlink() and path.read_bytes()==data, "existing release differs"
 else:
  with path.open("xb") as stream: stream.write(data)
print("DEPLOYED="+str(root))
"""

STOP = r"""
import json,os,signal,sys
from pathlib import Path
run=Path(sys.argv[1]); path=run/"runtime.json"
if path.exists():
 state=json.loads(path.read_text()); pid=state["pid"]
 cmd=Path(f"/proc/{pid}/cmdline")
 if cmd.exists():
  raw=cmd.read_bytes()
  assert b"robot_runtime.py" in raw and str(run).encode() in raw, "PID identity mismatch"
  os.kill(pid,signal.SIGINT)
  print("STOP_REQUESTED="+str(pid))
"""


def merge_robot_result(summary, result):
    """The collected executor result is authoritative for execution, not client startup."""
    if not isinstance(result, dict) or not isinstance(result.get("status"), str):
        raise ValueError("invalid collected executor result")
    if summary.get("status") == "INTERRUPTED":
        summary["robot_status"] = result["status"]
    else:
        summary["status"] = result["status"]
    for key in ("motion_calls_attempted", "completed_windows", "task_completed"):
        if key in result:
            summary[key] = result[key]
    summary["robot_error"] = result.get("error")
    summary["failure_phase"] = result.get("failure_phase")
    for key in ('dagger_fenced', 'dagger_reason', 'dagger_events_path'):
        summary[key] = result.get(key)


def publish_fast_completion(path, result):
    """Expose only an already verified terminal robot result to the MQTT worker.

    The executor publishes this result after endpoint verification, watchdog
    completion and GDK release.  SSH/process cleanup may safely continue after
    this acknowledgement without delaying the production controller.
    """
    if (
        not isinstance(result, dict)
        or result.get("task_completed") is not True
        or not str(result.get("status", "")).startswith("PASS_")
        or result.get("error") is not None
    ):
        return False
    task_id = os.environ.get("AGI1_TASK_ID")
    identity_text = os.environ.get("AGI1_CHECKPOINT_IDENTITY_JSON")
    execution_slot_id = os.environ.get("AGI1_EXECUTION_SLOT_ID")
    identity = json.loads(identity_text) if identity_text else None
    if task_id:
        if not isinstance(identity, dict) or not execution_slot_id:
            raise ValueError("fast completion requires checkpoint and execution-slot identity")
    elif identity is not None or execution_slot_id is not None:
        raise ValueError("incomplete fast-completion task identity")
    value = {
        "status": result["status"],
        "task_completed": True,
        "completed_windows": result.get("completed_windows", 0),
        "motion_calls_attempted": result.get("motion_calls_attempted", 0),
        "acknowledgement": "endpoint_verified_watchdog_clear_gdk_released",
        "created_monotonic_ns": time.monotonic_ns(),
        "task_id": task_id,
        "checkpoint_identity": identity,
        "execution_slot_id": execution_slot_id,
    }
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False))
    os.replace(temporary, path)
    return True


def recover_fast_completion_from_collected_result(path, result, runtime):
    """Publish a missed terminal proof after authoritative robot cleanup.

    The persistent executor can finish the task and close its transport before
    the policy client receives the terminal reply.  In that case the client
    report is incomplete, while the robot's collected result is authoritative.
    Recovery is allowed only after every robot-side child has stopped.
    """
    if path is None:
        return False
    if not isinstance(runtime, dict) or runtime.get("stopped") is not True:
        raise RuntimeError("cannot recover completion before robot runtime stops")
    if path.exists():
        return False
    return publish_fast_completion(path, result)


def load_config(path):
    config = json.loads(path.read_text())
    for key, default, maximum in (
        ("max_single_step_mm", 3.2, 5.0),
        ("max_observation_age_ms", 500, 650),
    ):
        value = config.setdefault(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError("invalid bounded trial limit: " + key)
    for key in ("policy_port", "observation_tunnel_port", "executor_tunnel_port"):
        if type(config[key]) is not int or not 1024 <= config[key] <= 65535:
            raise ValueError("invalid port: " + key)
    if (
        len({config[k] for k in ("policy_port", "observation_tunnel_port", "executor_tunnel_port")})
        != 3
    ):
        raise ValueError("ports must be distinct")
    if not config["robot_ssh"] or config["robot_ssh"].startswith("-"):
        raise ValueError("invalid SSH destination")
    remote = Path(config["robot_deploy_root"])
    if (
        not remote.is_absolute()
        or ".." in remote.parts
        or not any(
            str(remote).startswith(parent)
            for parent in (
                "/home/agi/vla_ct/bridges/",
                "/data/wxf/vla_runtime/model_1030/bridges/",
                "/data/wxf/vla_runtime/model_1030_faststart/bridges/",
                "/data/wxf/vla_runtime/dagger_agi1/bridges/",
            )
        )
    ):
        raise ValueError(
            "robot_deploy_root must be an isolated directory under "
            "an approved bridges root (including /data/wxf/vla_runtime/dagger_agi1/bridges/)"
        )
    return config


def make_bundle(config):
    sources = dict(ROBOT_FILES, g2_joint_anchored_trajectory=Path(config["pi05_solver"]))
    sources["g2_joint_anchored_trajectory.py"] = sources.pop("g2_joint_anchored_trajectory")
    payload = {name: path.read_bytes() for name, path in sources.items()}
    payload["single_step_limits.json"] = json.dumps(
        dict(
            max_translation_m=config["max_single_step_mm"] / 1000,
            max_prediction_age_ms=config["max_observation_age_ms"],
        ),
        sort_keys=True,
    ).encode()
    manifest = dict(
        robot_id="G2A0104C300331",
        files={name: hashlib.sha256(data).hexdigest() for name, data in sorted(payload.items())},
    )
    encoded = json.dumps(manifest, sort_keys=True).encode()
    release = hashlib.sha256(encoded).hexdigest()[:16]
    payload["manifest.json"] = encoded
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, data in sorted(payload.items()):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o644
            archive.addfile(entry, io.BytesIO(data))
    return output.getvalue(), manifest, release


def ssh_base(config):
    command = [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "ServerAliveInterval=5",
        "-o",
        "ServerAliveCountMax=3",
    ]
    if config.get("ssh_identity_file"):
        command.extend(["-o", "IdentitiesOnly=yes", "-i", config["ssh_identity_file"]])
    if config.get("ssh_control_path"):
        command.extend(["-o", "ControlPath=" + config["ssh_control_path"]])
    if config.get("ssh_bind_address"):
        command.extend(["-b", config["ssh_bind_address"]])
    return command


def remote(config, command, **kwargs):
    return subprocess.run(
        ssh_base(config) + [config["robot_ssh"], shlex.join(command)], check=True, **kwargs
    )


def free_port(port):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def verify_accelerator(device, torch_module=None):
    """Fail before loading weights if the workstation CUDA context is broken."""
    if torch_module is None:
        import torch as torch_module
    if not str(device).startswith("cuda"):
        raise RuntimeError("This checkpoint's FlashAttention deployment requires a CUDA device.")
    try:
        if not torch_module.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        torch_module.cuda.init()
        probe = torch_module.empty(1, device=device)
        torch_module.cuda.synchronize()
        del probe
    except Exception as error:
        raise RuntimeError(
            "Workstation GPU preflight failed; inspect nvidia-smi and the CUDA driver before "
            "loading GR00T. No robot executor was started. " + str(error)
        ) from error


def client_command(config, mode, calls, report, cycles=None):
    common = [
        "--model-path",
        config["model_path"],
        "--report",
        str(report),
        "--bridge-port",
        str(config["observation_tunnel_port"]),
        "--policy-port",
        str(config["policy_port"]),
    ]
    if mode == "preview":
        return [
            sys.executable,
            str(REPO / "agibot/scripts/run_agi2_official_policy_bridge.py"),
            *common,
            "--calls",
            str(calls),
        ]
    if mode in ("continuous", "continuous-shadow"):
        return [
            sys.executable,
            str(REPO / "agibot/scripts/run_agi2_continuous.py"),
            *common,
            "--executor-port",
            str(config["executor_tunnel_port"]),
            "--max-cycles",
            str(cycles or (120 if mode == "continuous" else 3)),
            *(["--execute"] if mode == "continuous" else []),
        ]
    return [
        sys.executable,
        str(REPO / "agibot/scripts/run_agi2_model_single_step.py"),
        *common,
        "--executor-port",
        str(config["executor_tunnel_port"]),
        *(["--execute"] if mode == "single" else []),
    ]


def unpack_artifacts(data, destination):
    destination.mkdir(exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for member in archive.getmembers():
            relative = Path(member.name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or not (member.isfile() or member.isdir())
            ):
                raise ValueError("unexpected remote artifact entry")
            path = destination / relative
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(archive.extractfile(member).read())


def main(*, load_policy=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEPLOY / "config.json")
    parser.add_argument(
        "--mode",
        choices=("doctor", "preview", "shadow", "single", "continuous", "continuous-shadow"),
        default="preview",
    )
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--station-reference", type=Path, help="Reference artifact for an explicit profile"
    )
    parser.add_argument(
        "--continuous-profile",
        type=Path,
        help="Explicit alternate continuous profile, included in release hashes",
    )
    parser.add_argument(
        "--cycles", type=int, help="continuous modes only; default 120 live / 3 shadow"
    )
    args = parser.parse_args()
    if args.cycles is not None and (
        args.mode not in ("continuous", "continuous-shadow") or not 1 <= args.cycles <= 200
    ):
        parser.error("--cycles requires a continuous mode and a count in 1..200")
    if not 1 <= args.calls <= 20 or (args.mode != "preview" and args.calls != 1):
        parser.error(
            "only preview allows multiple calls (1..20); a single-step session never retries"
        )
    config = load_config(args.config)
    external_policy = os.environ.get("AGI1_EXTERNAL_POLICY") == "1"
    resident_robot_bridge = os.environ.get("AGI1_RESIDENT_ROBOT_BRIDGE") == "1"
    fast_completion = os.environ.get("AGI1_FAST_COMPLETION") == "1"
    task_id = os.environ.get("AGI1_TASK_ID")
    identity_text = os.environ.get("AGI1_CHECKPOINT_IDENTITY_JSON")
    controller_prepared = os.environ.get("AGI1_CONTROLLER_PREPARED") == "1"
    resident_release_text = os.environ.get("AGI1_RESIDENT_RELEASE")
    resident_release = Path(resident_release_text) if resident_release_text else None
    activation_file_text = os.environ.get("AGI1_ACTIVATION_FILE")
    prepared_file_text = os.environ.get("AGI1_PREPARED_FILE")
    completion_file_text = os.environ.get("AGI1_COMPLETION_FILE")
    activation_file = Path(activation_file_text) if activation_file_text else None
    prepared_file = Path(prepared_file_text) if prepared_file_text else None
    completion_file = Path(completion_file_text) if completion_file_text else None
    policy_gate = (
        activation_file.with_suffix(activation_file.suffix + ".policy")
        if activation_file is not None
        else None
    )
    policy_ready = (
        activation_file.with_suffix(activation_file.suffix + ".client-ready")
        if activation_file is not None
        else None
    )
    if policy_gate is not None:
        policy_gate.unlink(missing_ok=True)
        policy_ready.unlink(missing_ok=True)
    if completion_file is not None:
        if not fast_completion or activation_file is None:
            raise RuntimeError("fast completion file requires the gated MQTT runtime")
        completion_file.unlink(missing_ok=True)
    if (activation_file is None) != (prepared_file is None):
        raise RuntimeError("AGI1 activation and prepared files must be configured together")
    if resident_release is not None:
        release_root = Path(config["robot_deploy_root"]) / "releases"
        if not external_policy or resident_release.parent != release_root:
            raise RuntimeError("resident release requires the MQTT external-policy runtime")
        if len(resident_release.name) != 16 or any(c not in "0123456789abcdef" for c in resident_release.name):
            raise RuntimeError("invalid resident release identifier")
    if resident_robot_bridge and (not external_policy or resident_release is None):
        raise RuntimeError("resident robot bridge requires the MQTT resident runtime")
    if args.continuous_profile:
        if args.mode not in ("continuous", "continuous-shadow", "doctor"):
            parser.error("alternate profile requires continuous mode or doctor")
        from agibot.tools.g2_continuous_contract import profile as validate_profile

        validate_profile(json.loads(args.continuous_profile.read_text()))
        ROBOT_FILES["continuous_profile.json"] = args.continuous_profile.resolve()
    if args.station_reference:
        if not args.continuous_profile:
            parser.error("--station-reference requires --continuous-profile")
        selected_profile = json.loads(args.continuous_profile.read_text())
        if hashlib.sha256(args.station_reference.read_bytes()).hexdigest() != selected_profile.get(
            "station_reference_sha256"
        ):
            parser.error("station reference hash differs from selected profile")
        reference = json.loads(args.station_reference.read_text())
        if reference.get("robot_id") != "G2A0104C300331" or reference.get(
            "placement_references"
        ) != selected_profile.get("placement_references"):
            parser.error("station reference identity/content differs from selected profile")
        ROBOT_FILES["station_reference.json"] = args.station_reference.resolve()
    tag = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    output = (args.output or REPO / "agibot/runs" / tag).resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary = dict(
        mode=args.mode,
        output=str(output),
        errors=[],
        cleanup_errors=[],
        execution_scope=(
            "receding_horizon_station_hold"
            if args.mode == "continuous"
            else "first_model_action_only"
            if args.mode == "single"
            else "no_motion"
        ),
        task_completed=False,
        task_completion_reason="This entry point has no station-arrival completion check.",
    )
    model = bridge = client = None
    policy_return_open = (
        json.loads(ROBOT_FILES["continuous_profile.json"].read_text()).get("task_kind")
        == "policy_return_open"
    )
    if policy_return_open and args.mode == "continuous":
        summary["execution_scope"] = "policy_return_open"
    logs = []
    remote_run = Path(config["robot_deploy_root"]) / "runs" / tag

    def interrupted(_signum, _frame):
        raise KeyboardInterrupt("launcher received termination signal")

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)

    def launch(name, command, env=None):
        log = (output / (name + ".log")).open("w")
        logs.append(log)
        return subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)

    try:
        if args.mode in ("single", "shadow"):
            from agibot.tools.g2_single_step_contract import validate_initial_reference

            validate_initial_reference(json.loads(ROBOT_FILES["initial_pose_reference.json"].read_text()))
            if args.mode == "single" and config.get("single_step_enabled") is not True:
                raise RuntimeError("AGI1 single-step commissioning has not passed")
        if args.mode == "continuous":
            from agibot.tools.g2_continuous_contract import require_live_reference

            require_live_reference(json.loads(ROBOT_FILES["continuous_profile.json"].read_text()))
        from agibot.tools.g2_groot_live_observation_client import get_bridge_info
        from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract
        from agibot.tools.g2_xichong_policy_identity import validate_resident_policy
        from gr00t.policy.server_client import PolicyClient

        contract = XichongPolicyContract()
        summary["checkpoint"] = contract.validate_checkpoint(Path(config["model_path"]))
        (output / "config.json").write_text(json.dumps(config, indent=2))
        ports = [] if resident_robot_bridge else [
            config["observation_tunnel_port"], config["executor_tunnel_port"]
        ]
        if not external_policy:
            ports.insert(0, config["policy_port"])
        for port in ports:
            free_port(port)
        if resident_release is None:
            bundle, manifest, version = make_bundle(config)
            (output / "robot_bundle.tar.gz").write_bytes(bundle)
            (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
            release = Path(config["robot_deploy_root"]) / "releases" / version
            print("[1/4] 核验并部署机器人依赖", flush=True)
            deployed = remote(
                config,
                ["python3", "-c", INSTALL, str(release)],
                input=bundle,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=30,
            )
            (output / "deploy.log").write_bytes(deployed.stdout + deployed.stderr)
        else:
            release = resident_release
            print(f"[1/4] 复用 MQTT worker 已部署的机器人 release：{release.name}", flush=True)
            (output / "deploy.log").write_text("REUSED_RESIDENT_RELEASE=" + str(release) + "\n")
        if controller_prepared and external_policy and args.mode in ("single", "continuous"):
            generation = remote(
                config,
                ["python3", "-c", "from pathlib import Path; print(Path('/data/logs/latest').resolve(strict=True))"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=8,
            )
            doctor = {"application_generation": generation.stdout.decode().strip()}
            (output / "doctor.log").write_text(
                "SKIPPED_REDUNDANT_DOCTOR=controller already verified by PREPARE\n"
            )
        else:
            checked = remote(
                config,
                ["bash", str(release / "robot_boot.sh"), "doctor"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=30,
            )
            (output / "doctor.log").write_bytes(checked.stdout)
            doctor = json.loads(checked.stdout.decode().split("DOCTOR=")[-1].splitlines()[0])
        if args.mode in ("single", "continuous") and not controller_prepared:
            state = doctor["controller_state"]
            collision_required = json.loads(
                ROBOT_FILES["continuous_profile.json"].read_text()
            ).get("native_collision_detection_enabled", True)
            if (
                (state["mode"], state["control_mode"], state["error_code"]) != (1, 1, 0)
                or state["error_msg"]
                or doctor["collision_protection"]
                != {"enabled": collision_required, "sensitivity": 3}
            ):
                summary.update(
                    status="BLOCKED_NO_MOTION",
                    motion_calls_attempted=0,
                    completed_windows=0,
                    failure_phase="CONTROLLER_PREFLIGHT",
                    controller_state=state,
                    collision_protection=doctor["collision_protection"],
                    robot_error="机器人尚未处于可执行的位置控制状态；未启动模型或发送动作。",
                )
                raise SystemExit(2)
        if args.mode == "doctor":
            summary["status"] = "PASS_DEPENDENCIES"
            return
        if load_policy and external_policy:
            print("[2/4] 复用 MQTT worker 常驻的官方 GR00T 模型", flush=True)
            deadline = time.monotonic() + 10
            while True:
                try:
                    with PolicyClient("127.0.0.1", config["policy_port"], timeout_ms=500) as policy:
                        if policy.ping():
                            contract.validate_modality(policy.get_modality_config())
                            validate_resident_policy(policy, config["model_path"])
                            break
                except (OSError, TimeoutError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("resident model server is unavailable")
                time.sleep(0.2)
        elif load_policy:
            verify_accelerator(config["device"])
            print("[2/4] 加载官方 GR00T 模型", flush=True)
            env = dict(
                os.environ,
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                NO_ALBUMENTATIONS_UPDATE="1",
            )
            model = launch(
                "policy",
                [
                    sys.executable,
                    str(REPO / "agibot/scripts/run_agi1_policy_server.py"),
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
                ],
                env,
            )
            deadline = time.monotonic() + 120
            while True:
                if model.poll() is not None:
                    raise RuntimeError("model server exited; inspect policy.log")
                try:
                    with PolicyClient("127.0.0.1", config["policy_port"], timeout_ms=500) as policy:
                        if policy.ping():
                            contract.validate_modality(policy.get_modality_config())
                            validate_resident_policy(policy, config["model_path"])
                            break
                except (OSError, TimeoutError):
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("model startup deadline")
                time.sleep(0.2)
        else:
            print("[2/4] 运行辅助检查或返回程序，不加载模型", flush=True)
        if args.mode in ("single", "continuous"):
            generation = remote(
                config,
                [
                    "python3",
                    "-c",
                    "from pathlib import Path; print(Path('/data/logs/latest').resolve(strict=True))",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=8,
            )
            if generation.returncode != 0:
                raise RuntimeError("cannot verify robot application generation")
            if generation.stdout.decode().strip() != doctor["application_generation"]:
                summary.update(
                    status="BLOCKED_NO_MOTION",
                    motion_calls_attempted=0,
                    completed_windows=0,
                    failure_phase="APPLICATION_RESTARTED",
                    robot_error="模型加载期间机器人应用已重启，原控制状态失效；未发送动作。",
                )
                raise SystemExit(2)
        print("[3/4] 启动机器人观测与所选执行模式：" + args.mode, flush=True)
        forwarding = []
        runtime_options = []
        if resident_robot_bridge:
            runtime_options.append("--external-observation")
        else:
            forwarding = [
                "-o",
                "ExitOnForwardFailure=yes",
                "-L",
                f"{config['observation_tunnel_port']}:127.0.0.1:19103",
            ]
            if args.mode != "preview":
                forwarding.extend(["-L", f"{config['executor_tunnel_port']}:127.0.0.1:9107"])
        bridge = launch(
            "robot_ssh",
            ssh_base(config)
            + forwarding
            + [
                config["robot_ssh"],
                shlex.join(
                    [
                        "bash",
                        str(release / "robot_boot.sh"),
                        "serve",
                        "--mode",
                        args.mode,
                        "--run",
                        str(remote_run),
                        *runtime_options,
                        *(["--task-id", task_id, "--checkpoint-identity-json", identity_text]
                          if task_id and identity_text else []),
                    ]
                ),
            ],
        )
        deadline = time.monotonic() + 30
        while True:
            if bridge.poll() is not None:
                raise RuntimeError("robot supervisor exited; inspect robot_ssh.log")
            try:
                contract.validate_bridge(
                    get_bridge_info("127.0.0.1", config["observation_tunnel_port"], timeout_s=1)
                )
                break
            except (OSError, TimeoutError):
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("observation startup deadline")
            time.sleep(0.2)

        def arm_executor_session():
            """Arm through one compact stream; direct callers also run fresh checks."""
            from agibot.tools.g2_executor_client import PersistentExecutorClient

            with PersistentExecutorClient(config["executor_tunnel_port"], timeout_s=20.0) as control:
                connect_deadline = time.monotonic() + 40
                while True:
                    if bridge.poll() is not None:
                        raise RuntimeError("robot supervisor exited before executor became available")
                    try:
                        start_info = control.request(dict(op="info", compact=True))
                        break
                    except (OSError, TimeoutError):
                        if time.monotonic() > connect_deadline:
                            raise TimeoutError("executor startup deadline")
                        time.sleep(0.1)
                if start_info.get("status") == "PREWARMED" and not start_info.get("ready"):
                    if start_info.get("runtime_variant") != "dagger_agi1_20261201":
                        raise RuntimeError("executor is not the faststart test version")
                    if start_info.get("controller_preflight_passed") is not True:
                        # MQTT already completed this check. Direct test entry
                        # points reuse the same channel and retain the check.
                        prepared = control.request(dict(
                            op="prepare_controller", runtime_variant="dagger_agi1_20261201"))
                        if prepared.get("status") != "PASS_PREPARED_CONTROLLER":
                            raise RuntimeError("controller START check failed: " + str(prepared))
                    arm_reply = control.request(dict(op="arm_session"))
                    if arm_reply.get("status") != "ARMING":
                        raise RuntimeError("resident executor arm request failed: " + str(arm_reply))
                    arm_deadline = time.monotonic() + 5
                    while True:
                        start_info = control.request(dict(op="info", compact=True))
                        if start_info.get("ready") or "result" in start_info:
                            break
                        if time.monotonic() > arm_deadline:
                            raise TimeoutError("resident executor did not arm after START")
                        time.sleep(0.02)
                if (
                    start_info.get("robot_id") != contract.robot_id
                    or start_info.get("execution_enabled") is not True
                    or start_info.get("ready") is not True
                    or "result" in start_info
                ):
                    raise RuntimeError("resident executor START health check failed: " + str(start_info))
                return start_info

        if activation_file is not None:
            # Warm the policy client and its observation connection before
            # START.  It is blocked on a separate gate and cannot submit an
            # executor request while the robot is navigating to point 33.
            client_env = dict(os.environ)
            client_env["AGI1_POLICY_GATE_FILE"] = str(policy_gate)
            client_env["AGI1_POLICY_READY_FILE"] = str(policy_ready)
            client = launch(
                "client",
                client_command(config, args.mode, args.calls, output / "client.json", args.cycles),
                env=client_env,
            )
            client_ready_deadline = time.monotonic() + 30
            while not policy_ready.exists():
                if client.poll() is not None:
                    raise RuntimeError("resident policy client exited before becoming ready")
                if bridge.poll() is not None:
                    raise RuntimeError("robot supervisor exited while warming policy client")
                if time.monotonic() > client_ready_deadline:
                    raise TimeoutError("resident policy client warmup deadline")
                time.sleep(0.02)
            prepared_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = prepared_file.with_suffix(".tmp")
            temporary.write_text(json.dumps({"status": "PREPARED", "remote_run": str(remote_run)}))
            os.replace(temporary, prepared_file)
            print("[3.5/4] 被动桥已预热，等待点位 33 到位后的 START", flush=True)
            deadline = time.monotonic() + 600
            while not activation_file.exists():
                if bridge.poll() is not None:
                    raise RuntimeError("robot supervisor exited while waiting for START")
                if model is not None and model.poll() is not None:
                    raise RuntimeError("model server exited while waiting for START")
                if time.monotonic() > deadline:
                    raise TimeoutError("START did not arrive after PREPARE")
                time.sleep(0.05)
            print("[3.5/4] 已收到 START，读取常驻执行桥最新健康状态", flush=True)
            start_info = arm_executor_session()
            (output / "start_preflight.log").write_text(json.dumps(start_info, indent=2))
            policy_gate.write_text("START\n")
            print("[3.5/4] START 短复核通过，放行常驻策略客户端", flush=True)
        if not load_policy and args.mode == "preview":
            print("[4/4] 只读相机检查，不发送运动", flush=True)
        elif not load_policy:
            print(
                "[4/4] 沿记录路径返回训练起点；保持夹持；"
                + ("实机分段执行" if args.mode == "continuous" else "影子检查，无运动"),
                flush=True,
            )
        elif args.mode == "continuous":
            print(
                "[4/4] 自主撤回：保持右夹爪张开，返回终点停稳后结束"
                if policy_return_open
                else "[4/4] 连续右臂推理：短段执行、反馈到位、新观测接续；到放料位保持夹持",
                flush=True,
            )
        elif args.mode == "single":
            print(
                "[4/4] 单步测试：仅执行 16 个预测中的第 1 点，随后退出；不会走完整工位路径",
                flush=True,
            )
        else:
            print("[4/4] 调用官方模型并保存结果；当前模式不发送运动", flush=True)
        if client is None:
            if args.mode in ("single", "continuous"):
                # Direct launches have no MQTT START file, but the executor is
                # still prewarmed and must be armed before completion polling.
                start_info = arm_executor_session()
                (output / "start_preflight.log").write_text(json.dumps(start_info, indent=2))
            client = launch(
                "client",
                client_command(config, args.mode, args.calls, output / "client.json", args.cycles),
            )
        client_deadline = time.monotonic() + (
            350 if args.mode.startswith("continuous") else 60 + 20 * args.calls
        )
        if args.mode.startswith("continuous") and json.loads(
            ROBOT_FILES["continuous_profile.json"].read_text()
        ).get("unlimited_stationary_wait"):
            client_deadline = float("inf")
        while client.poll() is None:
            if time.monotonic() > client_deadline:
                raise TimeoutError("client deadline exceeded; no request will be retried")
            time.sleep(0.2)
        if not (output / "client.json").exists():
            raise RuntimeError("client produced no report")
        report = json.loads((output / "client.json").read_text())
        if report.get("error"):
            summary["client_error"] = report["error"]
        if args.mode == "preview":
            summary["status"] = "PASS_PREVIEW" if report.get("contract_pass") else "FAILED"
        else:
            summary["status"] = report.get("result", {}).get(
                "status", "UNKNOWN_INSPECT_ROBOT_RESULT"
            )
            summary["motion_calls_attempted"] = report.get("result", {}).get(
                "motion_calls_attempted"
            )
        summary["client_exit_code"] = client.returncode
        if args.mode.startswith("continuous"):
            summary["task_completed"] = report.get("result", {}).get("task_completed") is True
            summary["completed_windows"] = report.get("result", {}).get("completed_windows", 0)
            summary["task_completion_reason"] = (
                "Robot feedback verified station pose while holding gripper."
                if summary["task_completed"]
                else "Station hold has not been verified."
            )
            if policy_return_open:
                summary["task_completion_reason"] = (
                    "Withdrawal endpoint verified with open gripper."
                    if summary["task_completed"]
                    else "Withdrawal endpoint has not been verified."
                )
            if json.loads(ROBOT_FILES["continuous_profile.json"].read_text()).get(
                "coupled_workflow"
            ):
                summary["execution_scope"] = "placement_release_return"
                summary["task_completion_reason"] = (
                    "Paired release and fresh-model withdrawal endpoint verified."
                    if summary["task_completed"]
                    else "Full placement/release/return not completed."
                )
            if completion_file is not None:
                publish_fast_completion(completion_file, report.get("result", {}))
    except (Exception, KeyboardInterrupt) as error:
        if isinstance(error, subprocess.CalledProcessError):
            (output / "failed_command.log").write_bytes(
                (error.stdout or b"") + (error.stderr or b"")
            )
        summary["errors"].append(f"{type(error).__name__}: {error}")
        summary["status"] = "INTERRUPTED" if isinstance(error, KeyboardInterrupt) else "FAILED"
    finally:
        if policy_gate is not None:
            policy_gate.unlink(missing_ok=True)
            policy_ready.unlink(missing_ok=True)
        if client and client.poll() is None:
            client.terminate()
            try:
                client.wait(timeout=5)
            except subprocess.TimeoutExpired:
                summary["cleanup_errors"].append("local client did not exit")
        if bridge:
            try:
                remote(
                    config,
                    ["python3", "-c", STOP, str(remote_run)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=10,
                )
                bridge.wait(timeout=35)
                if fast_completion and args.mode.startswith("continuous"):
                    # Production acknowledgement needs only the authoritative
                    # execution result and stopped-runtime proof.  Keep full
                    # artifacts on the robot instead of blocking DONE on a
                    # multi-megabyte tar transfer.
                    executor_result = json.loads(
                        remote(
                            config,
                            ["cat", str(remote_run / "continuous/result.json")],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            timeout=5,
                        ).stdout
                    )
                    runtime = json.loads(
                        remote(
                            config,
                            ["cat", str(remote_run / "runtime.json")],
                            stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE,
                            timeout=5,
                        ).stdout
                    )
                    (output / "robot_result.json").write_text(
                        json.dumps(executor_result, indent=2, ensure_ascii=False)
                    )
                    (output / "robot_runtime.json").write_text(
                        json.dumps(runtime, indent=2, ensure_ascii=False)
                    )
                    merge_robot_result(summary, executor_result)
                else:
                    collected = remote(
                        config,
                        ["tar", "-czf", "-", "-C", str(remote_run.parent), remote_run.name],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=30,
                    )
                    unpack_artifacts(collected.stdout, output / "robot")
                    executor_result = output / "robot" / tag / "continuous/result.json"
                    if args.mode.startswith("continuous") and executor_result.exists():
                        merge_robot_result(summary, json.loads(executor_result.read_text()))
                    runtime = json.loads((output / "robot" / tag / "runtime.json").read_text())
                if not runtime.get("stopped"):
                    raise RuntimeError("robot children did not all exit")
                if fast_completion and args.mode.startswith("continuous"):
                    recover_fast_completion_from_collected_result(
                        completion_file, executor_result, runtime
                    )
            except Exception as error:
                summary["cleanup_errors"].append(str(error))
        if model and model.poll() is None:
            model.send_signal(signal.SIGINT)
            try:
                model.wait(timeout=10)
            except subprocess.TimeoutExpired:
                model.terminate()
                model.wait(timeout=5)
        for log in logs:
            log.close()
        summary["remote_run"] = str(remote_run)
        (output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if summary["cleanup_errors"] or summary["errors"]:
        raise SystemExit(1)
    if not summary["status"].startswith("PASS"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
