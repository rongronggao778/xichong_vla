#!/usr/bin/env python3
"""Prepare the controller, then run one MQTT task with the resident model/release."""

import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
PROFILE = HERE / "profile_h4x2.json"
sys.path.insert(0, str(RUNTIME))


def prepare_robot_controller(config: dict, release: Path) -> dict:
    """Verify controller prerequisites without changing the site's collision policy."""
    from agibot.scripts import run_agi2_groot as launcher

    print(
        "[PREPARE] 保持现场碰撞配置并复核位控状态；静止短复核推迟到 START。",
        flush=True,
    )
    command = [
        "bash",
        "-lc",
        "source /home/agi/app/env.sh /home/agi/app >/dev/null && "
        f"cd {release} && python3 -u g2_prepare_xichong_agi1.py --phase prepare",
    ]
    try:
        completed = launcher.remote(
            config,
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=20,
        )
    except subprocess.CalledProcessError as error:
        output = (error.stdout or b"").decode(errors="replace").strip()
        if output:
            print(output, flush=True)
        raise RuntimeError(f"AGI1 controller PREPARE failed (exit {error.returncode})") from error

    output = completed.stdout.decode(errors="replace").strip()
    if output:
        print(output, flush=True)
    marker = "AGI1_PREFLIGHT="
    reports = [line[len(marker) :] for line in output.splitlines() if line.startswith(marker)]
    if not reports:
        raise RuntimeError("AGI1 controller PREPARE returned no preflight report")
    report = json.loads(reports[-1])
    if report.get("status") != "PASS_PREPARED_CONTROLLER":
        raise RuntimeError(f"AGI1 controller PREPARE was not ready: {report}")
    print(
        "[PREPARE] 控制器快速准备完成；继续预热被动桥，常驻模型保持加载。",
        flush=True,
    )
    return report


def main() -> int:
    release_text = os.environ.get("AGI1_RESIDENT_RELEASE")
    if os.environ.get("AGI1_EXTERNAL_POLICY") != "1" or not release_text:
        raise RuntimeError("MQTT task requires resident model and release")

    config = json.loads((HERE / "config.json").read_text())
    release = Path(release_text)
    expected_parent = Path(config["robot_deploy_root"]) / "releases"
    if release.parent != expected_parent:
        raise RuntimeError("resident release is outside the AGI1 deployment root")

    # The MQTT worker starts this process only after PREPARE. It performs the
    # controller check after START, while this process holds the executor and
    # policy client behind their no-motion gate. Direct/legacy callers still
    # perform the controller PREPARE here.
    if os.environ.get("AGI1_CONTROLLER_PREPARED") != "1":
        prepare_robot_controller(config, release)
        os.environ["AGI1_CONTROLLER_PREPARED"] = "1"
    else:
        print(
            "[PREPARE] MQTT worker defers the fresh controller check until START; "
            "executor and policy client remain prewarmed.",
            flush=True,
        )
    os.environ["AGI1_CONTINUOUS_PROFILE_OVERRIDE"] = str(PROFILE)

    from agibot.robot import run_agi2_inference as supervised

    supervised.REMOTE_GUARD = supervised.REMOTE_GUARD.replace("@AGI1_RELEASE@", str(release))
    result = supervised.main(["--coupled-workflow"])
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
