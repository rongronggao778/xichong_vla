#!/usr/bin/env python3
"""Fresh observation -> bounded prefix -> verified endpoint -> reobserve."""

import argparse
import json
import os
import socket
from pathlib import Path
import sys
import time


sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from agibot.tools.g2_groot_live_observation_client import G2LiveObservationClient  # noqa: E402
from agibot.tools.g2_executor_client import PersistentExecutorClient  # noqa: E402
from agibot.tools.g2_prediction_freshness import (  # noqa: E402
    MAX_PREDICTION_ATTEMPTS, prediction_preflight,
)
from agibot.tools.g2_stationary_verification import (  # noqa: E402
    sensor_stamp,
    stationary_verification,
)
from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract, plain  # noqa: E402
from gr00t.policy.server_client import PolicyClient  # noqa: E402
import numpy as np  # noqa: E402


def rpc(port, request):
    """One compact executor request; never reconnect or resend a submitted action."""
    encoded = json.dumps(request, allow_nan=False, separators=(",", ":")).encode() + b"\n"
    with socket.create_connection(("127.0.0.1", port), timeout=3) as connection:
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        connection.sendall(encoded)
        with connection.makefile("rb") as stream:
            reply = stream.readline(1_000_001)
        if not reply.endswith(b"\n") or len(reply) > 1_000_000:
            raise RuntimeError("invalid executor response")
        return json.loads(reply)


def finalize_cycle_evidence(cycle, snapshot, action, evidence_dir, record_release):
    """Persist this cycle's input after its submitted window resolves.

    Image compression and JSON conversion must not consume the observation
    budget between capture and submit. Never capture or substitute new evidence.
    """
    began = time.monotonic()
    cycle["raw_action"] = plain(action)
    receipt = cycle.get("receipt", {})
    release_rejected = (
        receipt.get("status") == "REJECTED_NO_MOTION"
        and "release_intent" in receipt.get("error", "")
    )
    stale_prediction = cycle.get("prediction_discarded_before_submit") is True
    if evidence_dir is not None and (record_release or release_rejected or stale_prediction):
        try:
            import cv2

            evidence_dir.mkdir(parents=True, exist_ok=True)
            paths = {}
            label = (
                "stale_attempt_%02d_input" % cycle["prediction_attempt"]
                if stale_prediction else "release_input" if record_release else "release_rejected"
            )
            for name in ("head_color_rgb", "hand_right_rgb"):
                destination = evidence_dir / f"{cycle['sequence']:04d}_{label}_{name}.png"
                if not cv2.imwrite(
                    str(destination), cv2.cvtColor(getattr(snapshot, name), cv2.COLOR_RGB2BGR)
                ):
                    raise OSError(f"cannot save {destination}")
                paths[name] = str(destination)
            key = ("stale_prediction_images" if stale_prediction else
                   "release_input_images" if record_release else "release_rejected_images")
            cycle[key] = paths
        except Exception as error:
            # Evidence failure cannot replace a robot-side failure or imply a
            # successful window. The original request is never retried.
            cycle["release_evidence_error"] = str(error)
    cycle["evidence_persistence_ms"] = (time.monotonic() - began) * 1000


def confirmed_unexecuted_receipt(info, sequence):
    receipt = info.get("last_receipt", {})
    if receipt.get("sequence") != sequence or receipt.get("status") != "REJECTED_NO_MOTION":
        raise RuntimeError("stationary verification outcome unknown; do not resend")
    return receipt


def synchronized_snapshot(robot, timeout_s=0.3):
    """Retry a transient sensor sampling-phase miss without relaxing synchronization."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            return robot.get_snapshot()
        except RuntimeError as error:
            if "state-camera timestamp skew" not in str(error) or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def wait_for_operator_confirmation(request, info):
    """Pause policy calls while the executor awaits an external human decision."""
    while info.get("operator_confirmation") and "result" not in info:
        time.sleep(0.03)
        info = request(dict(op="info", compact=True))
    return info


def wait_for_executor_ready(request, info, timeout_s, unlimited_wait, message):
    """Operator waiting is outside motion/settling timeouts and cycle counting."""
    deadline = float("inf") if unlimited_wait else time.monotonic() + timeout_s
    while (not info.get("ready") or info.get("operator_confirmation")) and "result" not in info:
        if info.get("operator_confirmation"):
            info = wait_for_operator_confirmation(request, info)
            # Any observation before the human decision is obsolete. The caller
            # obtains a new snapshot and action only after this ready check.
            deadline = float("inf") if unlimited_wait else time.monotonic() + timeout_s
            continue
        if time.monotonic() > deadline:
            raise TimeoutError(message)
        time.sleep(0.03)
        info = request(dict(op="info", compact=True))
    return info


def run_cycles(
    robot,
    policy,
    request,
    contract,
    report,
    maximum,
    execute,
    evidence_dir=None,
    gripper_reference=0.0,
    start_gate=None,
    ready_file=None,
):
    """No retry of any submitted request, including a lost acceptance response."""
    info = request(dict(op="info", compact=True))
    unlimited_wait = info.get("profile", {}).get("unlimited_stationary_wait", False)
    if info.get("profile", {}).get("task_kind") == "policy_return_open":
        gripper_reference = info["profile"]["gripper_hold_reference"]
    regions = info.get("profile", {}).get("scene_comparison_regions")
    if (
        info.get("backend") != "groot_continuous_hold_v1"
        or info.get("robot_id") != contract.robot_id
        or info.get("execution_enabled") is not execute
    ):
        raise RuntimeError("continuous executor identity/mode mismatch")
    if info.get("operator_confirmation"):
        info = wait_for_operator_confirmation(request, info)
    if "result" in info:
        report["result"] = info["result"]
        return
    contract.validate_bridge(robot.get_info())
    contract.validate_modality(policy.get_modality_config())
    # When PREPARE runs alongside traditional motion, do not request a
    # health-gated image or infer from an irrelevant scene.  Model weights and
    # network clients are already resident; START obtains the first fresh,
    # actionable observation at point 33.
    last_stamp = None
    if info.get("status") != "PREWARMED":
        warm = synchronized_snapshot(robot)
        policy.get_action(contract.observation(warm))
        last_stamp = min(i["timestamp_ns"] for i in warm.metadata["images"])
    if ready_file is not None:
        ready_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = ready_file.with_suffix(ready_file.suffix + ".tmp")
        temporary.write_text(json.dumps({"status": "POLICY_CLIENT_READY"}) + "\n")
        temporary.replace(ready_file)
    if start_gate is not None:
        # Connections and one no-motion warm inference are resident here.
        # Only the launcher may open this gate after START and preflight.
        while not start_gate.exists():
            time.sleep(0.01)
    completed_cycles = 0
    for_profile = info.get("profile", {})
    autonomous = bool(
        for_profile.get("coupled_workflow")
        and for_profile.get("release_position_gate") == "model_output"
        and not for_profile.get("operator_placement_confirmation", False)
    )
    while completed_cycles < maximum:
        info = request(dict(op="info", compact=True))
        info = wait_for_executor_ready(
            request, info, 12, unlimited_wait,
            "executor did not finish its completion check",
        )
        if "result" in info:
            report["result"] = info["result"]
            return
        if not info.get("ready"):
            raise RuntimeError("executor not ready for next observation")
        permit = info.get("stationary_permit")
        stationary = info.get("profile", {}).get("execution_strategy") == "stationary_segmented"
        if stationary and (not permit or permit.get("sequence") != info["sequence"]):
            raise RuntimeError("stationary permit missing from ready response")
        if stationary and info.get("profile", {}).get("coupled_workflow"):
            gripper_reference = permit["gripper_reference"]
        prediction_attempt = 0
        while True:
            capture_began = time.monotonic()
            capture_deadline = capture_began + 5
            capture_attempts = 1
            snapshot = synchronized_snapshot(robot)
            while stationary and sensor_stamp(snapshot.metadata) < permit["not_before_ns"]:
                if time.monotonic() > capture_deadline:
                    raise TimeoutError("no new observation after stationary settling")
                snapshot = synchronized_snapshot(robot)
                capture_attempts += 1
            snapshot_returned = time.monotonic()
            meta = snapshot.metadata
            camera_stamp = min(i["timestamp_ns"] for i in meta["images"])
            if last_stamp is not None and camera_stamp <= last_stamp:
                raise RuntimeError("camera frames did not advance")
            last_stamp = camera_stamp
            began = time.monotonic()
            observation = contract.observation(snapshot)
            observation_built = time.monotonic()
            action, _ = policy.get_action(observation)
            policy_returned = time.monotonic()
            targets = contract.decode(action, meta["right_eef_xyz_quaternion_xyzw"])
            targets_decoded = time.monotonic()
            inference_ms = (targets_decoded - began) * 1000
            payload = dict(
                op="submit_window",
                robot_id=contract.robot_id,
                clock_domain=meta["sensor_clock_domain"],
                sequence=info["sequence"],
                observation_ns=min(
                    camera_stamp,
                    meta["right_eef_tf_timestamp_ns"],
                    int(meta["right_joint_health"]["timestamp"]),
                ),
                source_snapshot_token=meta.get("snapshot_token"),
                source_pose=meta["right_eef_xyz_quaternion_xyzw"],
                targets=targets.tolist(),
            )
            payload_built = time.monotonic()
            # Local monotonic durations only; robot sensor timestamps remain solely
            # for the robot's unchanged freshness and source-observation checks.
            client_timing = dict(
                capture_request_to_snapshot_return_ms=(snapshot_returned - capture_began) * 1000,
                observation_build_ms=(observation_built - began) * 1000,
                policy_roundtrip_ms=(policy_returned - observation_built) * 1000,
                targets_decode_ms=(targets_decoded - policy_returned) * 1000,
                payload_build_ms=(payload_built - targets_decoded) * 1000,
            )
            cycle = dict(
                sequence=info["sequence"],
                inference_ms=inference_ms,
                observation=meta,
                observation_timing_ms=dict(getattr(snapshot, "client_timing_ms", {})),
                client_timing_clock="client_monotonic",
                client_timing_ms=client_timing,
                capture_attempts=capture_attempts,
                request=payload,
            )
            preflight = prediction_preflight(
                info.get("profile", {}), meta, capture_began, time.monotonic()
            )
            if preflight is not None:
                cycle["freshness_preflight"] = preflight
            if preflight is None or not preflight["discard"]:
                break
            cycle.update(
                prediction_discarded_before_submit=True, submit_attempts=0,
                discard_reason="conservative_observation_age_exceeds_original_limit",
                prediction_attempt=prediction_attempt + 1,
            )
            report.setdefault("discarded_predictions", []).append(cycle)
            # Persist the actual discarded prediction only after deciding it
            # cannot execute; subsequent attempts capture entirely new inputs.
            finalize_cycle_evidence(cycle, snapshot, action, evidence_dir, False)
            if not autonomous and prediction_attempt + 1 >= MAX_PREDICTION_ATTEMPTS:
                raise TimeoutError("three fresh predictions exceeded the unchanged observation age limit; no window submitted")
            prediction_attempt += 1
            info = request(dict(op="info", compact=True))
            if "result" in info:
                report["result"] = info["result"]
                return
            if not info.get("ready"):
                raise RuntimeError("executor changed state during unsubmitted prediction discard")
        report["cycles"].append(cycle)
        record_release = (
            info.get("profile", {}).get("record_release_observations", False)
            and any(row[7] < -0.03 for row in targets)
        )
        if stationary:
            payload["stationary_token"] = permit["token"]
        # Mark before touching the socket. An exception here must NEVER resend.
        cycle["submit_attempts"] = 1
        try:
            submit_started = time.monotonic()
            client_timing.update(
                snapshot_return_to_submit_ms=(submit_started - snapshot_returned) * 1000,
                capture_request_to_submit_ms=(submit_started - capture_began) * 1000,
            )
            # Ack timing stays in the local report, not the robot request.
            payload["client_timing_ms"] = dict(client_timing)
            payload["client_timing_clock"] = "client_monotonic"
            try:
                cycle["ack"] = request(payload)
            finally:
                client_timing["submit_roundtrip_ms"] = (time.monotonic() - submit_started) * 1000
            if cycle["ack"].get("status") != "PENDING":
                # It may have reached the station while this last image was inferred.
                final = request(dict(op="info", compact=True))
                if "result" in final:
                    report["result"] = final["result"]
                    return
                raise RuntimeError("window not accepted: " + str(cycle["ack"]))
            deadline = float("inf") if unlimited_wait else time.monotonic() + max(15, float(info.get("profile", {}).get("max_duration_s", 10)) + 10)
            while True:
                info = request(dict(op="info", compact=True))
                if info.get("operator_confirmation") and "result" not in info:
                    human_wait_began = time.monotonic()
                    info = wait_for_operator_confirmation(request, info)
                    human_wait_s = time.monotonic() - human_wait_began
                    cycle["operator_confirmation_wait_ms"] = (
                        cycle.get("operator_confirmation_wait_ms", 0.0) + human_wait_s * 1000
                    )
                    if deadline != float("inf"):
                        deadline += human_wait_s
                if "result" in info:
                    report["result"] = info["result"]
                    return
                if (
                    stationary
                    and info.get("status") == "VERIFYING_OBSERVATION"
                    and not cycle.get("verification_attempts")
                ):
                    checked_at = time.monotonic()
                    fresh = synchronized_snapshot(robot)
                    cycle["verification_observation"] = fresh.metadata
                    cycle["verification_evidence"] = {}
                    try:
                        contract.observation(fresh)
                        verification = stationary_verification(
                            snapshot, fresh, cycle["verification_evidence"], gripper_reference, regions,
                            info.get("profile", {}).get("scene_change_policy", "block"),
                            info.get("profile", {}).get("head_scene_fraction_limit", 0.01),
                            info.get("profile", {}).get(
                                "native_collision_detection_enabled", True
                            ),
                        )
                    except ValueError as error:
                        cycle["verification_error"] = str(error)
                        if evidence_dir is not None:
                            import cv2

                            evidence_dir.mkdir(parents=True, exist_ok=True)
                            for name in ("head_color_rgb", "hand_right_rgb"):
                                pair = np.concatenate(
                                    [getattr(snapshot, name), getattr(fresh, name)], axis=1
                                )
                                destination = evidence_dir / f"{cycle['sequence']:04d}_{name}.png"
                                if not cv2.imwrite(
                                    str(destination), cv2.cvtColor(pair, cv2.COLOR_RGB2BGR)
                                ):
                                    raise RuntimeError(
                                        "failed to save rejected observation pair"
                                    ) from error
                        raise
                    cycle["verification_roundtrip_ms"] = (time.monotonic() - checked_at) * 1000
                    cycle["verification_attempts"] = 1
                    cycle["verification_ack"] = request(
                        dict(
                            op="verify_stationary",
                            sequence=cycle["sequence"],
                            stationary_token=permit["token"],
                            stationary_verification=verification,
                        )
                    )
                    if cycle["verification_ack"].get("status") != "VERIFIED_PENDING":
                        # The original observation can expire while fresh images are in transit.
                        # Continue only after the robot explicitly proves this sequence never moved.
                        info = request(dict(op="info", compact=True))
                        if "result" in info:
                            report["result"] = info["result"]
                            return
                        receipt = confirmed_unexecuted_receipt(info, cycle["sequence"])
                        cycle["receipt"] = receipt
                        break
                receipt = info.get("last_receipt", {})
                if receipt.get("sequence") == cycle["sequence"]:
                    cycle["receipt"] = receipt
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("window result unknown; do not resubmit")
                time.sleep(0.03)
            if receipt["status"] == "DISCARDED_OPERATOR_RELEASE_CONFIRMATION_REQUIRED":
                if (receipt.get("acknowledgement") != "no_motion"
                        or receipt.get("skipped") is not True
                        or receipt.get("executed") is not False):
                    raise RuntimeError("operator-discard receipt lacks explicit no-motion proof")
                cycle["prediction_discarded_for_operator_confirmation"] = True
            elif receipt["status"] not in ("COMPLETED", "PASS_WINDOW_SHADOW", "REJECTED_NO_MOTION"):
                raise RuntimeError("unexpected window completion")
            if not autonomous or receipt["status"] in ("COMPLETED", "PASS_WINDOW_SHADOW"):
                completed_cycles += 1
            # A result can be published before cleanup marks READY or terminal.
            info = wait_for_executor_ready(
                request, info, 10, unlimited_wait,
                "executor failed to return ready",
            )
            if "result" in info:
                report["result"] = info["result"]
                return
            print(
                json.dumps(
                    dict(
                        sequence=cycle["sequence"],
                        status=receipt["status"],
                        model_indices=receipt.get("model_indices"),
                    )
                ),
                flush=True,
            )
        finally:
            finalize_cycle_evidence(cycle, snapshot, action, evidence_dir, record_release)
    final = request(dict(op="info", compact=True))
    if "result" not in final:
        request(dict(op="finish"))
        deadline = time.monotonic() + 12
        while "result" not in final:
            if time.monotonic() > deadline:
                raise TimeoutError("session final result unknown")
            time.sleep(0.03)
            final = request(dict(op="info", compact=True))
    report["result"] = final["result"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--bridge-port", type=int, default=19104)
    parser.add_argument("--policy-port", type=int, default=5556)
    parser.add_argument("--executor-port", type=int, default=19107)
    parser.add_argument("--max-cycles", type=int, default=120)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    start_gate_text = os.environ.get("AGI1_POLICY_GATE_FILE")
    ready_file_text = os.environ.get("AGI1_POLICY_READY_FILE")
    start_gate = Path(start_gate_text) if start_gate_text else None
    ready_file = Path(ready_file_text) if ready_file_text else None
    if not 1 <= args.max_cycles <= 200:
        parser.error("max-cycles must be 1..200")
    report = dict(
        cycles=[], execution_requested=args.execute, task_completed=False, gripper_commands=0
    )
    contract = XichongPolicyContract()
    try:
        contract.validate_checkpoint(args.model_path)
        # Complete an info roundtrip before any camera capture. Opening a fresh
        # forwarded SSH channel at submit consumed 51..299 ms of sensor age.
        with PersistentExecutorClient(args.executor_port) as executor:
            deadline = time.monotonic() + 40
            while True:
                try:
                    info = executor.request(dict(op="info", compact=True))
                    if info.get("ready") or info.get("status") == "PREWARMED" or "result" in info:
                        break
                except OSError:
                    pass
                if time.monotonic() > deadline:
                    raise TimeoutError("continuous executor startup failed")
                time.sleep(0.1)
            with (
                G2LiveObservationClient("127.0.0.1", args.bridge_port) as robot,
                PolicyClient("127.0.0.1", args.policy_port, timeout_ms=15000) as policy,
            ):
                run_cycles(
                    robot, policy, executor.request, contract, report,
                    args.max_cycles, args.execute,
                    evidence_dir=args.report.parent / "verification",
                    start_gate=start_gate, ready_file=ready_file,
                )
            report["executor_transport"] = dict(
                persistent=True, connections=executor.connection_count,
                read_only_info_reconnects=executor.info_reconnects,
                mutation_retries=0,
            )
        report["task_completed"] = report.get("result", {}).get("task_completed") is True
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    finally:
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(
            json.dumps(
                dict(
                    cycles=len(report["cycles"]),
                    task_completed=report["task_completed"],
                    status=report.get("result", {}).get("status"),
                    error=report.get("error"),
                )
            )
        )
    if report.get("error"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
