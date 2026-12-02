#!/usr/bin/env python3
"""Independent AGI1 Xichong inference. Default: local configuration validation only."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
sys.path.insert(0, str(RUNTIME))
ROBOT_ID = "G2A0104C300331"
DESTINATION = "agi@10.20.17.77"


def configuration():
    from agibot.scripts import run_agi2_groot as launcher
    from agibot.tools.g2_continuous_contract import profile

    config = launcher.load_config(HERE / "config.json")
    settings = profile(json.loads((HERE / "profile.json").read_text()))
    if config.get("robot_id") != ROBOT_ID or config["robot_ssh"] != DESTINATION:
        raise ValueError("AGI1 destination/identity mismatch")
    if settings["robot_id"] != ROBOT_ID or settings["max_actions"] != 1:
        raise ValueError("AGI1 requires its own identity and one model action per cycle")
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
    from agibot.tools.g2_xichong_policy_contract import XichongPolicyContract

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
        from agibot.robot import run_agi2_inference as supervised

        supervised.REMOTE_GUARD = supervised.REMOTE_GUARD.replace("@AGI1_RELEASE@", release)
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
        command += ["--cycles", "3"]
    return subprocess.call(command, cwd=RUNTIME)


if __name__ == "__main__":
    raise SystemExit(main())
