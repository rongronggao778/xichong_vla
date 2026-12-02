#!/usr/bin/env python3
"""Submit exactly one fresh official model prediction; never retry a motion request."""

import argparse
import json
from pathlib import Path
import sys
import time


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agibot.scripts.run_agi2_resident_window_shadow import rpc  # noqa: E402
from agibot.tools.g2_groot_live_observation_client import G2LiveObservationClient  # noqa: E402
from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract, plain  # noqa: E402
from gr00t.policy.server_client import PolicyClient  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--bridge-port", type=int, default=19104)
    parser.add_argument("--executor-port", type=int, default=19107)
    parser.add_argument("--policy-port", type=int, default=5556)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    report = dict(
        submit_attempts=0,
        execution_requested=args.execute,
        gripper_commands=0,
        selected_model_action_indices=[0],
        task_completed=False,
        task_completion_reason="Single-step test only; station arrival is not evaluated.",
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    contract = XichongPolicyContract()
    try:
        contract.validate_checkpoint(args.model_path)
        deadline = time.monotonic() + 40
        while True:
            try:
                info = rpc(args.executor_port, dict(op="info"))
                if info.get("ready"):
                    break
            except OSError:
                pass
            if time.monotonic() > deadline:
                raise RuntimeError("single-step executor not ready")
            time.sleep(0.1)
        if (
            info.get("backend") != "groot_single_step_v1"
            or info.get("robot_id") != contract.robot_id
            or info.get("execution_enabled") is not args.execute
        ):
            raise RuntimeError("wrong executor identity/mode")
        report["executor_info"] = info
        with (
            G2LiveObservationClient("127.0.0.1", args.bridge_port) as robot,
            PolicyClient("127.0.0.1", args.policy_port, timeout_ms=15000) as policy,
        ):
            contract.validate_bridge(robot.get_info())
            contract.validate_modality(policy.get_modality_config())
            warm = robot.get_snapshot()
            policy.get_action(contract.observation(warm))
            snapshot = robot.get_snapshot()
            metadata = snapshot.metadata
            if min(i["timestamp_ns"] for i in metadata["images"]) <= min(
                i["timestamp_ns"] for i in warm.metadata["images"]
            ):
                raise RuntimeError("camera frame did not advance")
            began = time.monotonic()
            action, _ = policy.get_action(contract.observation(snapshot))
            report["inference_ms"] = 1000 * (time.monotonic() - began)
            targets = contract.decode(action, metadata["right_eef_xyz_quaternion_xyzw"])
            request = dict(
                op="submit_first",
                robot_id=contract.robot_id,
                clock_domain=metadata["sensor_clock_domain"],
                cursor=0,
                observation_ns=min(
                    *(i["timestamp_ns"] for i in metadata["images"]),
                    metadata["right_eef_tf_timestamp_ns"],
                    int(metadata["right_joint_health"]["timestamp"]),
                ),
                source_pose=metadata["right_eef_xyz_quaternion_xyzw"],
                targets=targets.tolist(),
            )
            report.update(
                observation=metadata,
                observation_timing_ms=snapshot.client_timing_ms,
                raw_action=plain(action),
                request=request,
            )
            report["submit_attempts"] = 1
            report["ack"] = rpc(args.executor_port, request)
            if report["ack"].get("status") != "PENDING":
                raise RuntimeError("request not accepted: " + str(report["ack"]))
            deadline = time.monotonic() + 15
            while True:
                info = rpc(args.executor_port, dict(op="info"))
                if "result" in info:
                    report["result"] = info["result"]
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError("result unavailable; inspect robot report, never resubmit")
                time.sleep(0.02)
            report["final_observation"] = robot.get_state()
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k in ("inference_ms", "submit_attempts", "error")
                }
            )
        )
        if "result" in report:
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in report["result"].items()
                        if k not in ("samples", "request", "settled_state")
                    }
                )
            )


if __name__ == "__main__":
    main()
