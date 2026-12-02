#!/usr/bin/env python3
"""Read-only snapshot/policy latency benchmark, with an optional local data sink.

This script never connects to an executor or a broker. It does not start robot
services. The optional sink is created by this process on a random loopback port
and accepts only BENCHMARK_DATA packets, containing inert action-shaped data.
All cross-host age estimates use elapsed durations, never clock subtraction.
"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import socket
import socketserver
import sys
import threading
import time


SINK_OPERATION = "BENCHMARK_DATA"


def percentile(values, percent):
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    index = (len(ordered) - 1) * percent / 100
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def summarize(calls):
    stages = {}
    for call in calls:
        for key, value in call.get("metrics_ms", {}).items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                stages.setdefault(key, []).append(float(value))
        for key, value in call.get("observation_timing_ms", {}).items():
            if key.endswith("_ms") and isinstance(value, (int, float)) and math.isfinite(value):
                stages.setdefault("observation." + key, []).append(float(value))
    return {
        key: dict(count=len(values), min=min(values), p50=percentile(values, 50),
                  p95=percentile(values, 95), max=max(values))
        for key, values in sorted(stages.items())
    }


class ReadOnlySink:
    """Disposable loopback-only receiver; has no control imports or callbacks."""

    def __init__(self):
        records = self.records = []

        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                self.connection.settimeout(3)
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                raw = self.rfile.readline(65537)
                if not raw.endswith(b"\n") or len(raw) > 65536:
                    return
                packet = json.loads(raw)
                if packet.get("op") != SINK_OPERATION:
                    return
                receipt = dict(
                    status="RECORDED_NO_EXECUTION", bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(), motor_commands_sent=0,
                )
                records.append(receipt)
                self.wfile.write(json.dumps(receipt, separators=(",", ":")).encode() + b"\n")

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

        self.server = Server(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def record(self, encoded):
        # The destination is exclusively our freshly created loopback sink;
        # there is deliberately no argument for an executor or arbitrary port.
        with socket.create_connection(self.server.server_address, timeout=3) as connection:
            connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            connection.sendall(encoded)
            with connection.makefile("rb") as stream:
                raw_reply = stream.readline(65537)
        if not raw_reply.endswith(b"\n") or len(raw_reply) > 65536:
            raise RuntimeError("invalid local sink response")
        reply = json.loads(raw_reply)
        if (
            reply.get("status") != "RECORDED_NO_EXECUTION"
            or reply.get("motor_commands_sent") != 0
            or reply.get("bytes") != len(encoded)
            or reply.get("sha256") != hashlib.sha256(encoded).hexdigest()
        ):
            raise RuntimeError("local sink receipt mismatch")
        return reply


class RemoteAgeProbe:
    """Only the dedicated read-only probe forward is permitted, with a handshake."""

    def __init__(self, port, robot_id, clock_domain):
        if port != 29179:
            raise ValueError("age probe must use its dedicated loopback forward 29179")
        self.port, self.robot_id, self.clock_domain = port, robot_id, clock_domain
        self.transport = None

    def __enter__(self):
        from agibot.tools.g2_executor_client import PersistentExecutorClient

        self.transport = PersistentExecutorClient(self.port)
        try:
            self.transport.__enter__()
            info = self.exchange(b'{"op":"info"}\n')
            self.validate_reply(info)
            if (info.get("status") != "READ_ONLY_PROBE_READY"
                    or info.get("allowed_operations") != ["info", SINK_OPERATION]):
                raise RuntimeError("not the dedicated read-only age probe")
        except Exception:
            self.transport.__exit__(*sys.exc_info())
            self.transport = None
            raise
        return self

    def __exit__(self, *exception):
        if self.transport is not None:
            self.transport.__exit__(*exception)
            self.transport = None

    def validate_reply(self, reply):
        if (reply.get("schema") != "xichong_read_only_age_probe_v1"
                or reply.get("robot_id") != self.robot_id
                or reply.get("sensor_clock_domain") != self.clock_domain
                or reply.get("control_api_exposed") is not False
                or reply.get("motor_commands_sent") != 0):
            raise RuntimeError("read-only probe identity/domain mismatch")

    def exchange(self, encoded):
        if self.transport is None:
            raise RuntimeError("read-only probe must be connected before snapshots")
        # The shared production transport preserves no-retry semantics for all
        # diagnostic data frames. Only info may safely reconnect after loss.
        return self.transport.request(json.loads(encoded))

    def record(self, encoded, metadata):
        if metadata.get("sensor_clock_domain") != self.clock_domain:
            raise RuntimeError("observation clock domain changed")
        reply = self.exchange(encoded)
        self.validate_reply(reply)
        if (reply.get("status") != "RECORDED_NO_EXECUTION"
                or reply.get("payload_bytes") != len(encoded)
                or reply.get("payload_sha256") != hashlib.sha256(encoded).hexdigest()):
            raise RuntimeError("read-only probe receipt mismatch")
        return reply


def finite_number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def append_age_bounds(metrics, metadata, snapshot_total_ms, post_snapshot_ms, suffix):
    age = metadata.get("sensor_age_at_capture_end_ms")
    if finite_number(age):
        # Capture end occurs somewhere inside the measured snapshot call.
        # Therefore the entire client snapshot duration is a conservative upper
        # bound on capture-end-to-snapshot-return delay. No host clocks are mixed.
        metrics[f"age_lower_bound_at_{suffix}_ms"] = age + post_snapshot_ms
        metrics[f"age_upper_bound_at_{suffix}_ms"] = age + snapshot_total_ms + post_snapshot_ms
        capture_ms = metadata.get("capture_duration_ms")
        if finite_number(capture_ms) and 0 <= capture_ms <= snapshot_total_ms:
            # This remote elapsed duration is wholly inside the local snapshot
            # interval; subtracting elapsed durations needs no synchronized epoch.
            metrics[f"age_tighter_upper_bound_at_{suffix}_ms"] = (
                age + snapshot_total_ms - capture_ms + post_snapshot_ms
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True, help="runtime containing agibot/")
    parser.add_argument("--bridge-host", default="127.0.0.1")
    parser.add_argument("--bridge-port", type=int, default=19104)
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=5556)
    parser.add_argument("--with-policy", action="store_true", help="calculate model output only")
    parser.add_argument("--model-path", type=Path, help="optional checkpoint identity validation")
    parser.add_argument("--recorded-warmup-config", type=Path,
                        help="run exactly two recorded-input policy calculations before sampling")
    parser.add_argument("--calls", type=int, default=10)
    parser.add_argument("--timeout-s", type=float, default=10)
    parser.add_argument("--interval-s", type=float, default=0)
    parser.add_argument("--no-sink", action="store_true", help="skip the disposable local JSON sink")
    parser.add_argument("--age-probe-port", type=int, choices=[29179],
                        help="dedicated read-only PHC probe via loopback forward 29179")
    parser.add_argument("--save-snapshot", type=Path, help="new .npz with first actual input/JPEG bytes")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.calls <= 1000 or args.timeout_s <= 0 or args.interval_s < 0:
        parser.error("calls must be 1..1000; timeout must be positive; interval nonnegative")
    if not (args.runtime / "agibot").is_dir():
        parser.error("--runtime must contain agibot/")
    if args.recorded_warmup_config and not args.with_policy:
        parser.error("recorded warmup requires --with-policy")
    if args.save_snapshot and (args.save_snapshot.suffix != ".npz" or args.save_snapshot.exists()):
        parser.error("--save-snapshot must be a new .npz path")
    if args.report.exists():
        parser.error("--report must be a new path to preserve prior evidence")

    sys.path.insert(0, str(args.runtime.resolve()))
    import numpy as np
    from agibot.tools.g2_groot_live_observation_client import G2LiveObservationClient

    class RecordingObservationClient(G2LiveObservationClient):
        def _request(self, operation, *positional, **keywords):
            packet = super()._request(operation, *positional, **keywords)
            if operation == "snapshot" and args.save_snapshot:
                self.saved_packet = packet
            return packet

    report = dict(
        mode="READ_ONLY_OBSERVATION_AND_OPTIONAL_POLICY", runtime=str(args.runtime.resolve()),
        bridge_host=args.bridge_host, bridge_port=args.bridge_port,
        policy_requested=args.with_policy, policy_port=args.policy_port if args.with_policy else None,
        executor_connected=False, broker_connected=False, motor_commands_sent=0,
        age_bound_note=("Bounds use sensor age at capture end plus local elapsed durations. "
                        "They are diagnostic bounds, not the executor's true acceptance age; "
                        "no cross-host monotonic timestamps are subtracted."),
        calls=[], errors=[],
    )
    first_snapshot = first_packet = None
    previous_stamp = None
    try:
        with ExitStack() as stack:
            robot = stack.enter_context(RecordingObservationClient(
                args.bridge_host, args.bridge_port, timeout_s=args.timeout_s,
            ))
            report["bridge_info"] = robot.get_info()
            policy = contract = None
            if args.with_policy:
                from agibot.tools.g2_xichong_policy_contract import XichongPolicyContract
                from gr00t.policy.server_client import PolicyClient

                contract = XichongPolicyContract()
                if args.model_path:
                    contract.validate_checkpoint(args.model_path)
                    report["model_path"] = str(args.model_path.resolve())
                contract.validate_bridge(report["bridge_info"])
                policy = stack.enter_context(PolicyClient(
                    args.policy_host, args.policy_port, timeout_ms=max(15000, int(args.timeout_s * 1000)),
                ))
                contract.validate_modality(policy.get_modality_config())
            if args.recorded_warmup_config is not None:
                warmup_config = json.loads(args.recorded_warmup_config.read_text())
                if (warmup_config.get("policy_port") != args.policy_port
                        or warmup_config.get("model_path") != str(args.model_path)):
                    raise ValueError("recorded warmup config differs from benchmark model/port")
                sys.path.insert(0, str(args.recorded_warmup_config.resolve().parent))
                from g2_xichong_policy_warmup import warm_resident_policy

                report["recorded_policy_warmup"] = warm_resident_policy(
                    warmup_config, policy=policy, contract=contract,
                )
            sink = None if args.no_sink else stack.enter_context(ReadOnlySink())
            age_probe = None
            if args.age_probe_port is not None:
                age_probe = stack.enter_context(RemoteAgeProbe(
                    args.age_probe_port, report["bridge_info"]["robot_id"],
                    report["bridge_info"]["sensor_clock_domain"],
                ))
                report["age_probe_port"] = args.age_probe_port
                report["age_probe_transport"] = "PersistentExecutorClient"
            for index in range(args.calls):
                call = dict(index=index, metrics_ms={})
                report["calls"].append(call)
                began = time.monotonic()
                try:
                    snapshot = robot.get_snapshot()
                    snapshot_ready = time.monotonic()
                    metadata = snapshot.metadata
                    call["metadata"] = metadata
                    call["observation_timing_ms"] = dict(getattr(snapshot, "client_timing_ms", {}))
                    call["source_payload_sha256"] = getattr(snapshot, "source_payload_sha256", {})
                    call["preprocessing"] = getattr(snapshot, "preprocessing", {})
                    stamp = min(item["timestamp_ns"] for item in metadata["images"])
                    if previous_stamp is not None and stamp <= previous_stamp:
                        raise RuntimeError("camera frames did not advance; no policy call made")
                    previous_stamp = stamp
                    snapshot_ms = (snapshot_ready - began) * 1000
                    metrics = call["metrics_ms"]
                    metrics["snapshot_total_ms"] = snapshot_ms
                    for name in ("capture_duration_ms", "sensor_age_at_capture_end_ms", "camera_skew_ms",
                                 "maximum_state_camera_skew_ms", "state_pair_skew_ms"):
                        if finite_number(metadata.get(name)):
                            metrics["server." + name] = metadata[name]
                    for name, value in metadata.get("capture_timing_ms", {}).items():
                        if name.endswith("_ms") and finite_number(value):
                            metrics["server." + name] = value
                    append_age_bounds(metrics, metadata, snapshot_ms, 0, "snapshot_return")
                    if args.save_snapshot and first_snapshot is None:
                        first_snapshot, first_packet = snapshot, getattr(robot, "saved_packet", None)
                    policy_began = time.monotonic()
                    if policy is not None:
                        observation = contract.observation(snapshot)
                        observation_built = time.monotonic()
                        action, _ = policy.get_action(observation)
                        policy_returned = time.monotonic()
                        targets = contract.decode(action, metadata["right_eef_xyz_quaternion_xyzw"]).tolist()
                        targets_decoded = time.monotonic()
                        metrics.update(
                            observation_build_ms=(observation_built - policy_began) * 1000,
                            policy_roundtrip_ms=(policy_returned - observation_built) * 1000,
                            targets_decode_ms=(targets_decoded - policy_returned) * 1000,
                        )
                    else:
                        pose = list(metadata["right_eef_xyz_quaternion_xyzw"])
                        gripper = metadata.get("right_gripper", {}).get("training_position", 0)
                        targets = [pose + [gripper] for _ in range(16)]
                    payload_began = time.monotonic()
                    payload = dict(
                        op=SINK_OPERATION, robot_id=metadata["robot_id"],
                        clock_domain=metadata["sensor_clock_domain"], sequence=index,
                        observation_ns=min(stamp, metadata["right_eef_tf_timestamp_ns"],
                                           int(metadata["right_joint_health"]["timestamp"])),
                        source_snapshot_token=metadata.get("snapshot_token"),
                        source_pose=metadata["right_eef_xyz_quaternion_xyzw"], targets=targets,
                    )
                    payload_built = time.monotonic()
                    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode() + b"\n"
                    serialized = time.monotonic()
                    metrics.update(
                        payload_build_ms=(payload_built - payload_began) * 1000,
                        payload_serialize_ms=(serialized - payload_built) * 1000,
                        snapshot_return_to_serialized_ms=(serialized - snapshot_ready) * 1000,
                        capture_request_to_serialized_ms=(serialized - began) * 1000,
                    )
                    call["payload_bytes"] = len(encoded)
                    append_age_bounds(metrics, metadata, snapshot_ms,
                                      (serialized - snapshot_ready) * 1000, "serialized")
                    if age_probe is not None:
                        probe_began = time.monotonic()
                        call["age_probe_receipt"] = age_probe.record(encoded, metadata)
                        probe_returned = time.monotonic()
                        metrics["age_probe_roundtrip_ms"] = (probe_returned - probe_began) * 1000
                        metrics["capture_request_to_age_probe_reply_ms"] = (probe_returned - began) * 1000
                        metrics["receiver_observation_age_ms"] = call["age_probe_receipt"]["receiver_age_ms"]
                        metrics["receiver_frame_receive_ms"] = call["age_probe_receipt"]["receiver_frame_receive_ms"]
                        metrics["receiver_parse_validate_ms"] = call["age_probe_receipt"]["receiver_parse_validate_ms"]
                        if "receiver_wait_for_first_byte_ms" in call["age_probe_receipt"]:
                            metrics["receiver_wait_for_first_byte_ms"] = call["age_probe_receipt"]["receiver_wait_for_first_byte_ms"]
                        call["age_probe_transport_timing_ms"] = dict(age_probe.transport.last_request_timing_ms)
                    if sink is not None:
                        sink_began = time.monotonic()
                        call["local_sink_receipt"] = sink.record(encoded)
                        sink_returned = time.monotonic()
                        metrics["local_sink_roundtrip_ms"] = (sink_returned - sink_began) * 1000
                        metrics["capture_request_to_sink_reply_ms"] = (sink_returned - began) * 1000
                        append_age_bounds(metrics, metadata, snapshot_ms,
                                          (sink_returned - snapshot_ready) * 1000, "sink_reply")
                except Exception as error:
                    call["error"] = f"{type(error).__name__}: {error}"
                    call["failed_after_ms"] = (time.monotonic() - began) * 1000
                    report["errors"].append(dict(index=index, error=call["error"]))
                print(json.dumps(dict(index=index, error=call.get("error"), **call["metrics_ms"])), flush=True)
                if args.interval_s:
                    time.sleep(args.interval_s)
            report["local_sink_record_count"] = len(sink.records) if sink is not None else 0
            if age_probe is not None:
                report["age_probe_connection_count"] = age_probe.transport.connection_count
                report["age_probe_info_reconnects"] = age_probe.transport.info_reconnects
        if args.save_snapshot and first_snapshot is not None:
            args.save_snapshot.parent.mkdir(parents=True, exist_ok=True)
            values = dict(
                head_color_rgb=first_snapshot.head_color_rgb,
                hand_right_rgb=first_snapshot.hand_right_rgb,
                metadata_json=np.array(json.dumps(first_snapshot.metadata, allow_nan=False)),
                source_payload_sha256_json=np.array(json.dumps(first_snapshot.source_payload_sha256)),
                preprocessing_json=np.array(json.dumps(first_snapshot.preprocessing)),
            )
            if first_packet is not None:
                for record, blob in zip(first_packet[0]["images"], first_packet[1], strict=True):
                    values["source_encoded_" + record["name"]] = np.frombuffer(blob, dtype=np.uint8)
            with args.save_snapshot.open("xb") as output:
                np.savez_compressed(output, **values)
            report["saved_snapshot"] = str(args.save_snapshot.resolve())
    except Exception as error:
        report["errors"].append(dict(error=f"{type(error).__name__}: {error}"))
    finally:
        report["summary_ms"] = summarize(report["calls"])
        report["summary_after_first_ms"] = summarize(report["calls"][1:])
        report["complete"] = not report["errors"] and len(report["calls"]) == args.calls
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x") as output:
            json.dump(report, output, indent=2, allow_nan=False)
        print(json.dumps(dict(report=str(args.report.resolve()), complete=report["complete"],
                              errors=len(report["errors"]), motor_commands_sent=0)), flush=True)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
