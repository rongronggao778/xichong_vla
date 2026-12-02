#!/usr/bin/env python3
"""Loopback-only PHC observation-age probe; no robot SDK or control imports.

Only info and BENCHMARK_DATA are accepted. Payloads are inert JSON data. Nothing
is forwarded to another service. The sole device access is PTPClock's read-only
PHC descriptor; no action or controller connection exists in this process.
"""

import argparse
import hashlib
import json
from pathlib import Path
import signal
import socket
import socketserver
import sys
import threading
import time


SCHEMA = "xichong_read_only_age_probe_v1"
ROBOT_ID = "G2A0104C300331"
DOMAIN = "linux_phc:/dev/ptp_xgi0"
DATA_OPERATION = "BENCHMARK_DATA"
MAX_FRAME_BYTES = 65536


def validate_request(packet, robot_id=ROBOT_ID, clock_domain=DOMAIN):
    if not isinstance(packet, dict):
        raise ValueError("request must be a JSON object")
    operation = packet.get("op")
    if operation not in ("info", DATA_OPERATION):
        raise ValueError("operation is not read-only diagnostic data")
    if operation == "info":
        if set(packet) != {"op"}:
            raise ValueError("info accepts no payload fields")
        return operation
    if packet.get("robot_id") != robot_id:
        raise ValueError("robot_id mismatch")
    if packet.get("clock_domain") != clock_domain:
        raise ValueError("sensor clock domain mismatch")
    timestamp = packet.get("observation_ns")
    if type(timestamp) is not int or timestamp <= 0:
        raise ValueError("invalid observation timestamp")
    allowed = {"op", "robot_id", "clock_domain", "sequence", "observation_ns",
               "source_snapshot_token", "source_pose", "targets", "client_timing_ms",
               "client_timing_clock"}
    if set(packet) - allowed:
        raise ValueError("unexpected diagnostic fields")
    return operation


def probe_info(robot_id=ROBOT_ID, clock_domain=DOMAIN):
    return dict(schema=SCHEMA, status="READ_ONLY_PROBE_READY", robot_id=robot_id,
                sensor_clock_domain=clock_domain, control_api_exposed=False,
                motor_commands_sent=0, allowed_operations=["info", DATA_OPERATION])


def evaluate_packet(packet, clock, robot_id=ROBOT_ID):
    operation = validate_request(packet, robot_id, clock.domain)
    if operation == "info":
        return probe_info(robot_id, clock.domain)
    receiver_ns = clock.now_ns()
    age_ms = (receiver_ns - packet["observation_ns"]) / 1e6
    if age_ms < 0:
        raise ValueError("observation timestamp is in the future")
    return dict(schema=SCHEMA, status="RECORDED_NO_EXECUTION", robot_id=robot_id,
                sensor_clock_domain=clock.domain, motor_commands_sent=0,
                control_api_exposed=False, receiver_age_ms=age_ms,
                receiver_ptp_ns=receiver_ns)


def reject_nonfinite(value):
    raise ValueError("non-finite JSON value")


def make_server(port, clock, stopping):
    """Create a loopback data-only server; injectable clock is for CPU tests."""
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            self.connection.settimeout(30)
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not stopping.is_set():
                began_ns = time.monotonic_ns()
                try:
                    first = self.rfile.read(1)
                    if not first:
                        return
                    first_byte_ns = time.monotonic_ns()
                    raw = first + self.rfile.readline(MAX_FRAME_BYTES)
                    received_ns = time.monotonic_ns()
                    if len(raw) > MAX_FRAME_BYTES or not raw.endswith(b"\n"):
                        raise ValueError("invalid diagnostic frame")
                    packet = json.loads(raw, parse_constant=reject_nonfinite)
                    reply = evaluate_packet(packet, clock)
                    evaluated_ns = time.monotonic_ns()
                    if reply["status"] == "RECORDED_NO_EXECUTION":
                        reply.update(
                            payload_bytes=len(raw), payload_sha256=hashlib.sha256(raw).hexdigest(),
                            receiver_wait_for_first_byte_ms=(first_byte_ns - began_ns) / 1e6,
                            receiver_frame_receive_ms=(received_ns - first_byte_ns) / 1e6,
                            receiver_parse_validate_ms=(evaluated_ns - received_ns) / 1e6,
                        )
                        print(json.dumps(reply, separators=(",", ":")), flush=True)
                except Exception as error:
                    reply = dict(schema=SCHEMA, status="ERROR", error=f"{type(error).__name__}: {error}",
                                 motor_commands_sent=0, control_api_exposed=False)
                self.wfile.write(json.dumps(reply, allow_nan=False, separators=(",", ":")).encode() + b"\n")
                self.wfile.flush()

    class Server(socketserver.TCPServer):
        allow_reuse_address = False

    server = Server(("127.0.0.1", port), Handler)
    server.timeout = 0.3
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock-module-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, choices=[19109], default=19109)
    args = parser.parse_args()
    aid = Path("/data/version/aid_info.yaml").read_text()
    if ROBOT_ID not in aid:
        raise SystemExit("robot AID mismatch")
    sys.path.insert(0, str(args.clock_module_dir.resolve()))
    from g2_ptp_clock import PTPClock

    clock = PTPClock()
    if clock.domain != DOMAIN:
        clock.close()
        raise SystemExit("unexpected PHC clock domain")
    stopping = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda *_: stopping.set())

    try:
        with make_server(args.port, clock, stopping) as server:
            print(json.dumps(dict(event="ready", bind=f"127.0.0.1:{args.port}", **probe_info())), flush=True)
            while not stopping.is_set():
                server.handle_request()
    finally:
        clock.close()
        print(json.dumps(dict(event="stopped", motor_commands_sent=0)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
