#!/usr/bin/env python3
"""AGI1 observations -> official PolicyClient -> GDK target previews, never motion."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from agibot.tools.g2_groot_live_observation_client import G2LiveObservationClient  # noqa: E402
from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract, plain  # noqa: E402
from gr00t.policy.server_client import PolicyClient  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--bridge-host", default="127.0.0.1")
    parser.add_argument("--bridge-port", type=int, default=19103)
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=5556)
    parser.add_argument("--calls", type=int, default=5)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.calls <= 100:
        parser.error("--calls must be in 1..100")
    contract = XichongPolicyContract()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": contract.validate_checkpoint(args.model_path),
        "processor_config_sha256": hashlib.sha256(
            (args.model_path / "processor_config.json").read_bytes()
        ).hexdigest(),
        "mode": "observation_and_target_preview_only",
        "execution_authorized": False,
        "motor_commands_sent": 0,
        "calls": [],
        "errors": [],
    }
    previous_sensor_timestamp = None
    try:
        with (
            G2LiveObservationClient(args.bridge_host, args.bridge_port) as robot,
            PolicyClient(
                args.policy_host,
                args.policy_port,
                timeout_ms=15000,
            ) as policy,
        ):
            if not policy.ping():
                raise RuntimeError("official policy server unavailable")
            contract.validate_modality(policy.get_modality_config())
            report["bridge_info"] = robot.get_info()
            contract.validate_bridge(report["bridge_info"])
            report["initial_robot_state"] = robot.get_state()
            for index in range(args.calls):
                started = time.monotonic()
                snapshot = robot.get_snapshot()
                observation_started = time.monotonic()
                observation = contract.observation(snapshot)
                sensor_timestamp = min(
                    record["timestamp_ns"] for record in snapshot.metadata["images"]
                )
                if (
                    previous_sensor_timestamp is not None
                    and sensor_timestamp <= previous_sensor_timestamp
                ):
                    raise ValueError(
                        "camera timestamps did not advance; refusing a cached observation"
                    )
                previous_sensor_timestamp = sensor_timestamp
                infer_started = time.monotonic()
                action, info = policy.get_action(observation)
                infer_seconds = time.monotonic() - infer_started
                decoding_started = time.monotonic()
                targets = contract.decode(
                    action, snapshot.metadata["right_eef_xyz_quaternion_xyzw"]
                )
                decode_seconds = time.monotonic() - decoding_started
                metadata = snapshot.metadata
                # Full request time is an upper bound on response transport time.
                age_upper_bound_s = (
                    metadata["sensor_age_at_capture_end_ms"] / 1000 + time.monotonic() - started
                )
                report["calls"].append(
                    {
                        "index": index,
                        "snapshot": metadata,
                        "raw_policy_action": plain(action),
                        "targets_xyz_xyzw_gripper": targets.tolist(),
                        "gdk_target_previews": contract.target_preview(targets),
                        "policy_info": plain(info),
                        "inference_seconds": infer_seconds,
                        "client_timing_ms": {
                            **snapshot.client_timing_ms,
                            "observation_build_ms": (infer_started - observation_started) * 1000,
                            "inference_ms": infer_seconds * 1000,
                            "action_decode_ms": decode_seconds * 1000,
                        },
                        "observation_age_upper_bound_at_prediction_s": age_upper_bound_s,
                        "contract_pass": True,
                        "execution_authorized": False,
                        "robot_error_code": metadata["motion_control_health"]["error_code"],
                    }
                )
                if index == 0:
                    np.savez_compressed(
                        args.report.with_suffix(".observation.npz"),
                        head_color_rgb=snapshot.head_color_rgb,
                        hand_right_rgb=snapshot.hand_right_rgb,
                        right_pose=np.asarray(metadata["right_eef_xyz_quaternion_xyzw"]),
                        right_gripper=np.asarray(metadata["right_gripper"]["training_position"]),
                    )
                print(
                    json.dumps(
                        {
                            "call": index,
                            "contract_pass": True,
                            "inference_ms": round(infer_seconds * 1000, 2),
                            "motor_commands_sent": 0,
                        }
                    ),
                    flush=True,
                )
            report["final_robot_state"] = robot.get_state()
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    finally:
        report["contract_pass"] = len(report["calls"]) == args.calls and not report["errors"]
        args.report.write_text(
            json.dumps(plain(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    if not report["contract_pass"]:
        raise SystemExit("Bridge validation failed: " + "; ".join(report["errors"]))


if __name__ == "__main__":
    main()
