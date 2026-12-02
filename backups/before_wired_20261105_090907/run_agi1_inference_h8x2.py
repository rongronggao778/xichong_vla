#!/usr/bin/env python3
"""Independent AGI1 Xichong H8x2 inference. Default: local validation only."""

import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys


HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
sys.path.insert(0, str(RUNTIME))
ROBOT_ID = "G2A0104C300331"
DESTINATION = "agi@10.20.17.77"
PROFILE = HERE / "profile_h8x2.json"


def configure_resident_policy(config):
    """Reuse a compatible server when the configured policy port is already occupied."""
    host = "127.0.0.1"
    port = int(config["policy_port"])
    with socket.socket() as probe:
        probe.settimeout(0.2)
        occupied = probe.connect_ex((host, port)) == 0
    if not occupied:
        os.environ.pop("AGI1_EXTERNAL_POLICY", None)
        return False

    from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract
    from agibot.tools.g2_xichong_policy_identity import validate_resident_policy
    from gr00t.policy.server_client import PolicyClient

    try:
        with PolicyClient(host, port, timeout_ms=1000) as policy:
            if not policy.ping():
                raise RuntimeError("policy ping returned false")
            XichongPolicyContract().validate_modality(policy.get_modality_config())
            validate_resident_policy(policy, config["model_path"])
    except Exception as error:
        raise RuntimeError(
            f"policy port {port} is occupied, but the resident model identity or modality is incompatible; restart the AGI1 worker"
        ) from error
    os.environ["AGI1_EXTERNAL_POLICY"] = "1"
    return True


def configuration():
    from agibot.scripts import run_agi2_groot as launcher
    from agibot.tools.g2_continuous_contract import profile

    config = launcher.load_config(HERE / "config.json")
    settings = profile(json.loads(PROFILE.read_text()))
    launcher.ROBOT_FILES["continuous_profile.json"] = PROFILE
    if config.get("robot_id") != ROBOT_ID or config["robot_ssh"] != DESTINATION:
        raise ValueError("AGI1 destination/identity mismatch")
    if (
        settings["robot_id"] != ROBOT_ID
        or settings["max_actions"] != 8
        or settings.get("full_h16") is not False
        or settings.get("adaptive_station_horizon") is not False
        or settings.get("interpolation_substeps_per_model_action") != 2
        or settings.get("native_collision_detection_enabled") is not False
        or settings.get("horizon_profile") != "H8_x2"
    ):
        raise ValueError("AGI1 H8x2 requires eight model rows and two control samples per row")
    if not settings.get("coupled_workflow"):
        raise ValueError("full placement/release/return workflow required")
    if Path(config["robot_deploy_root"]).name != "groot_n17_xichong_agi1":
        raise ValueError("AGI1 deployment directory must remain isolated")
    return launcher, config, settings


def require_execution(config, settings):
    from agibot.tools.g2_continuous_contract import require_live_reference

    if config.get("execution_enabled") is not True:
        raise RuntimeError("AGI1 execution disabled: validate station and robot parameters first")
    require_live_reference(settings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--dry-run", action="store_true", help="local checks only; no SSH/model/motion"
    )
    modes.add_argument(
        "--doctor",
        action="store_true",
        help="deploy isolated dependencies and read robot status; no motion",
    )
    modes.add_argument(
        "--shadow",
        action="store_true",
        help="model and live observations, without action execution",
    )
    modes.add_argument(
        "--execute", action="store_true", help="explicitly execute after AGI1 commissioning"
    )
    modes.add_argument("--single-step", action="store_true", help="one bounded first model action; no gripper commands")
    modes.add_argument("--single-step-shadow", action="store_true", help="single-step inference and planning without motion")
    args = parser.parse_args(argv)
    launcher, config, settings = configuration()
    from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract

    checkpoint = XichongPolicyContract().validate_checkpoint(Path(config["model_path"]))
    if args.single_step:
        if config.get("single_step_enabled") is not True:
            raise RuntimeError("AGI1 single-step commissioning has not passed; run --single-step-shadow first")
        bundle, _, version = launcher.make_bundle(config)
        release = str(Path(config["robot_deploy_root"]) / "releases" / version)
        launcher.remote(config, ["python3", "-c", launcher.INSTALL, release], input=bundle, timeout=30)
        from agibot.robot import run_agi2_inference as supervised

        supervised.REMOTE_GUARD = supervised.REMOTE_GUARD.replace("@AGI1_RELEASE@", release)
        return supervised.main(["--single-step"])
    if args.single_step_shadow:
        return subprocess.call([
            sys.executable, str(RUNTIME / "agibot/scripts/run_agi2_groot.py"),
            "--config", str(HERE / "config.json"), "--mode",
            "single" if args.single_step else "shadow",
        ], cwd=RUNTIME)
    if not (args.doctor or args.shadow or args.execute):
        bundle, manifest, version = launcher.make_bundle(config)
        print(
            json.dumps(
                dict(
                    robot_ssh=config["robot_ssh"],
                    robot_id=ROBOT_ID,
                    checkpoint=checkpoint,
                    max_actions=settings["max_actions"],
                    interpolation_substeps_per_model_action=settings[
                        "interpolation_substeps_per_model_action"
                    ],
                    horizon_profile=settings["horizon_profile"],
                    task="model placement -> release -> return",
                    execution_enabled=config["execution_enabled"],
                    station_reference_status=settings["station_reference_status"],
                    deployment=config["robot_deploy_root"],
                    release=version,
                    dependency_files=len(manifest["files"]),
                    validation="PASS_LOCAL_ONLY",
                    motor_commands_sent=0,
                ),
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    if args.execute:
        require_execution(config, settings)
        # Deploy the exact hashed release before opening the independent stop channel.
        bundle, _, version = launcher.make_bundle(config)
        release = str(Path(config["robot_deploy_root"]) / "releases" / version)
        launcher.remote(
            config, ["python3", "-c", launcher.INSTALL, release], input=bundle, timeout=30
        )
        # Restore the controller settings that force calibration/mode changes can
        # alter, then prove a stationary position-control state before loading
        # the model or opening any action channel.
        launcher.remote(
            config,
            [
                "bash",
                "-lc",
                "source /home/agi/app/env.sh /home/agi/app >/dev/null && "
                f"cd {release} && python3 -u g2_prepare_xichong_agi1.py "
                "--native-collision disabled",
            ],
            timeout=20,
        )
        from agibot.robot import run_agi2_inference as supervised

        supervised.REMOTE_GUARD = supervised.REMOTE_GUARD.replace("@AGI1_RELEASE@", release)
        os.environ["AGI1_CONTINUOUS_PROFILE_OVERRIDE"] = str(PROFILE)
        if configure_resident_policy(config):
            print(f"复用端口 {config['policy_port']} 上已预加载的 GR00T 模型。", flush=True)
        return supervised.main(["--coupled-workflow"])
    command = [
        sys.executable,
        str(RUNTIME / "agibot/scripts/run_agi2_groot.py"),
        "--config",
        str(HERE / "config.json"),
        "--mode",
        "doctor" if args.doctor else "continuous-shadow",
    ]
    if args.shadow:
        command += ["--cycles", "3", "--continuous-profile", str(PROFILE)]
    return subprocess.call(command, cwd=RUNTIME)


if __name__ == "__main__":
    raise SystemExit(main())
