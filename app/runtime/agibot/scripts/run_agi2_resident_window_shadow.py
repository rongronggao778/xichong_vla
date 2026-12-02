#!/usr/bin/env python3
"""Official GR00T -> resident robot-side whole-window preflight, no motion."""

import argparse
import json
from pathlib import Path
import socket
import sys
import time
import uuid


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agibot.tools.g2_groot_live_observation_client import G2LiveObservationClient  # noqa: E402
from agibot.tools.g2_groot_window_core import CausalChunkQueue  # noqa: E402
from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract, plain  # noqa: E402
from gr00t.policy.server_client import PolicyClient  # noqa: E402


def rpc(port, request):
    with socket.create_connection(("127.0.0.1", port), timeout=3) as connection:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.sendall(json.dumps(request, allow_nan=False).encode() + b"\n")
        with connection.makefile("rb") as stream:
            reply = stream.readline(1_000_001)
        if not reply.endswith(b"\n") or len(reply) > 1_000_000:
            raise RuntimeError("invalid validator response")
        return json.loads(reply)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--bridge-port", type=int, default=19104)
    parser.add_argument("--validator-port", type=int, default=19106)
    parser.add_argument("--policy-port", type=int, default=5556)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.calls <= 50:
        parser.error("calls must be in 1..50")
    contract = XichongPolicyContract()
    contract.validate_checkpoint(args.model_path)
    report = dict(
        mode="resident_whole_window_shadow",
        execution_enabled=False,
        motor_commands_sent=0,
        calls=[],
        errors=[],
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    try:
        deadline = time.monotonic() + 25
        while True:
            info = rpc(args.validator_port, dict(op="info"))
            if info.get("ready"):
                break
            if time.monotonic() > deadline:
                raise RuntimeError("validator warmup timeout")
            time.sleep(0.1)
        if (
            info["robot_id"] != contract.robot_id
            or info["execution_enabled"] is not False
            or info.get("backend") != "groot_resident_whole_window_shadow_v1"
        ):
            raise RuntimeError("wrong validator identity/mode")
        report["validator_info"] = info
        with (
            G2LiveObservationClient("127.0.0.1", args.bridge_port) as robot,
            PolicyClient("127.0.0.1", args.policy_port, timeout_ms=15000) as policy,
        ):
            contract.validate_bridge(robot.get_info())
            contract.validate_modality(policy.get_modality_config())
            report["initial_robot_state"] = robot.get_state()
            warm = robot.get_snapshot()
            started = time.monotonic()
            policy.get_action(contract.observation(warm))
            report["model_warmup_ms"] = (time.monotonic() - started) * 1000
            previous = None
            for index in range(args.calls):
                began = time.monotonic()
                snapshot = robot.get_snapshot()
                metadata = snapshot.metadata
                observation = contract.observation(snapshot)
                camera_stamp = min(i["timestamp_ns"] for i in metadata["images"])
                if previous is not None and camera_stamp <= previous:
                    raise RuntimeError("cached camera observation")
                previous = camera_stamp
                started = time.monotonic()
                action, _ = policy.get_action(observation)
                infer_ms = (time.monotonic() - started) * 1000
                targets = contract.decode(action, metadata["right_eef_xyz_quaternion_xyzw"])
                chunk_id = "window_" + uuid.uuid4().hex
                chunk = CausalChunkQueue(chunk_id, targets)
                observation_ns = min(
                    camera_stamp,
                    metadata["right_eef_tf_timestamp_ns"],
                    int(metadata["right_joint_health"]["timestamp"]),
                )
                request = dict(
                    op="submit_preview",
                    id=chunk_id,
                    robot_id=contract.robot_id,
                    clock_domain=metadata["sensor_clock_domain"],
                    observation_ns=observation_ns,
                    source_pose=metadata["right_eef_xyz_quaternion_xyzw"],
                    targets=targets.tolist(),
                    cursor=chunk.cursor,
                )
                started = time.monotonic()
                ack = rpc(args.validator_port, request)
                ack_ms = (time.monotonic() - started) * 1000
                if ack.get("status") != "PENDING":
                    raise RuntimeError(f"validator did not accept preview: {ack}")
                deadline = time.monotonic() + 10
                while True:
                    result = rpc(args.validator_port, dict(op="result", id=chunk_id))
                    if result.get("status") in ("PASS_WINDOW_SHADOW", "BLOCKED"):
                        break
                    if time.monotonic() > deadline:
                        raise RuntimeError("window preflight deadline expired")
                    time.sleep(0.02)
                if result.get("action_count", 0):
                    chunk.reserve(result["action_count"])
                entry = dict(
                    index=index,
                    request=request,
                    ack=ack,
                    result=result,
                    inference_ms=infer_ms,
                    ack_roundtrip_ms=ack_ms,
                    total_client_ms=(time.monotonic() - began) * 1000,
                    observation_timing_ms=snapshot.client_timing_ms,
                    chunk_digest=chunk.digest,
                    cursor_after_preview=chunk.cursor,
                    reserved_indices=chunk.pending,
                    raw_policy_action=plain(action),
                )
                # A preview is not an executed window. Never manufacture completion.
                chunk.fail()
                report["calls"].append(entry)
                print(json.dumps(dict(index=index, **result)), flush=True)
            report["final_robot_state"] = robot.get_state()
    except Exception as error:
        report["errors"].append(f"{type(error).__name__}: {error}")
    finally:
        report["complete"] = len(report["calls"]) == args.calls and not report["errors"]
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False))
    if not report["complete"]:
        raise SystemExit("; ".join(report["errors"]))


if __name__ == "__main__":
    main()
