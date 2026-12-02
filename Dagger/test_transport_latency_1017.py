"""Offline transport/framing tests; no GDK initialization or robot commands."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import statistics
import struct
import sys
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "runtime"), str(ROOT / "runtime/agibot/robot"),
                str(ROOT / "runtime/agibot/tools")]

import cv2
import numpy as np

from agibot.robot.g2_groot_right_observation_bridge import (
    MAX_REQUEST_BYTES, SCHEMA, _model_input_image_record, _read_request, _send_packet,
)
from agibot.tools.g2_groot_live_observation_client import (
    _recv_exact, _request_on_connection, _snapshot_from_packet,
)


def header(blobs=()):
    return dict(schema=SCHEMA, control_api_exposed=False, live_execution_enabled=False,
                motor_commands_sent=0, images=[dict(name=name, payload_bytes=len(blob))
                for name, blob in zip(("head_color", "hand_right"), blobs)])


class ChunkedReceive:
    def __init__(self, data, chunk=3):
        self.data = data
        self.chunk = chunk

    def recv_into(self, target, count):
        size = min(count, self.chunk, len(self.data))
        target[:size] = self.data[:size]
        self.data = self.data[size:]
        return size


class PartialSender:
    def __init__(self, limit):
        self.limit = limit
        self.data = bytearray()

    def sendmsg(self, buffers):
        payload = b"".join(buffers)[:self.limit]
        self.data.extend(payload)
        return len(payload)


def sample_images():
    rng = np.random.default_rng(17)
    result = []
    for name, shape in (("head_color", (720, 1280, 3)), ("hand_right", (480, 640, 3))):
        pixels = rng.integers(0, 256, size=shape, dtype=np.uint8)
        ok, image = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 98])
        assert ok
        record = dict(name=name, width=shape[1], height=shape[0], timestamp_ns=12345,
                      encoding="JPEG", color_format="BGR", bit_depth=8,
                      payload_bytes=len(image))
        result.append((record, image.tobytes()))
    return result


class TransportLatency1017Tests(unittest.TestCase):
    def test_recv_exact_handles_fragmented_tcp(self):
        self.assertEqual(_recv_exact(ChunkedReceive(b"abcdefghij"), 10), b"abcdefghij")

    def test_recv_exact_fails_on_truncated_image(self):
        with self.assertRaisesRegex(ConnectionError, "3/4"):
            _recv_exact(ChunkedReceive(b"abc"), 4)

    def test_recv_exact_zero_and_negative(self):
        self.assertEqual(_recv_exact(ChunkedReceive(b"abc"), 0), b"")
        with self.assertRaises(ValueError):
            _recv_exact(ChunkedReceive(b"abc"), -1)

    def test_sendmsg_handles_partial_writes_and_preserves_jpeg_bytes(self):
        blobs = [b"abc" * 100, b"defgh" * 100]
        original = header(blobs)
        for limit in (1, 4, 17, 8000):
            sender = PartialSender(limit)
            _send_packet(sender, original, blobs)
            count = struct.unpack("!I", sender.data[:4])[0]
            response = json.loads(sender.data[4:4 + count])
            self.assertEqual(sender.data[4 + count:], b"".join(blobs))
            self.assertEqual(response["bridge_response_payload_bytes"], 800)
            self.assertGreater(response["bridge_response_ready_monotonic_ns"], 0)
        self.assertNotIn("bridge_response_ready_monotonic_ns", original)

    def test_sendmsg_closed_socket_is_fatal(self):
        with self.assertRaises(ConnectionError):
            _send_packet(PartialSender(0), header(), [])

    def test_sendall_portable_fallback(self):
        class Sender:
            def sendall(self, data):
                self.data = data
        sender = Sender()
        _send_packet(sender, header(), [])
        self.assertEqual(struct.unpack("!I", sender.data[:4])[0], len(sender.data) - 4)

    def test_persistent_request_reader_preserves_coalesced_requests(self):
        client, server = socket.socketpair()
        try:
            server.settimeout(0.5)
            client.sendall(b'{"op":"info"}\n{"op":"state"}\n')
            buffer = bytearray()
            self.assertEqual(_read_request(server, buffer), {"op": "info"})
            self.assertEqual(_read_request(server, buffer), {"op": "state"})
            self.assertEqual(buffer, b"")
        finally:
            client.close()
            server.close()

    def test_request_limit_applies_to_each_line_not_next_request(self):
        client, server = socket.socketpair()
        try:
            server.settimeout(0.5)
            first = json.dumps({"op": "info", "padding": "x" * (MAX_REQUEST_BYTES - 40)}).encode()
            client.sendall(first + b'\n{"op":"state"}\n')
            buffer = bytearray()
            self.assertEqual(_read_request(server, buffer)["op"], "info")
            self.assertEqual(_read_request(server, buffer), {"op": "state"})
        finally:
            client.close()
            server.close()

    def test_oversized_request_stays_rejected(self):
        client, server = socket.socketpair()
        try:
            client.sendall(b"x" * (MAX_REQUEST_BYTES + 1) + b"\n")
            with self.assertRaisesRegex(ValueError, "too large"):
                _read_request(server, bytearray())
        finally:
            client.close()
            server.close()

    def test_persistent_packets_and_segment_timings(self):
        client, server = socket.socketpair()
        errors = []
        blobs = [b"a" * 31, b"b" * 47]
        def serve():
            try:
                buffer = bytearray()
                for _ in range(2):
                    self.assertEqual(_read_request(server, buffer), {"op": "snapshot"})
                    _send_packet(server, header(blobs), blobs)
            except BaseException as error:
                errors.append(error)
        thread = threading.Thread(target=serve)
        thread.start()
        try:
            client.settimeout(2.0)
            for _ in range(2):
                timing = {}
                metadata, received = _request_on_connection(client, "snapshot", timing_ms=timing)
                self.assertEqual(received, blobs)
                self.assertEqual(metadata["bridge_response_payload_bytes"], 78)
                self.assertEqual(timing["image_payload_bytes"], 78)
                for key in ("request_write_ms", "capture_and_first_byte_wait_ms", "receive_header_ms",
                            "receive_images_ms", "receive_head_color_ms", "receive_hand_right_ms"):
                    self.assertGreaterEqual(timing[key], 0)
        finally:
            client.close()
            thread.join(timeout=2)
            server.close()
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_preprocessing_parallel_is_byte_identical_at_quality_98(self):
        images = sample_images()
        sequential = [_model_input_image_record(record, blob, 98) for record, blob in images]
        with ThreadPoolExecutor(max_workers=2) as pool:
            parallel = list(pool.map(lambda item: _model_input_image_record(*item, 98), images))
        self.assertEqual(sequential, parallel)
        for record, _ in parallel:
            self.assertEqual((record["width"], record["height"]), (640, 480))
            self.assertEqual(record["server_preprocessing"]["jpeg_quality"], 98)
            self.assertEqual(record["timestamp_ns"], 12345)
        snapshot_header = header([blob for _, blob in sequential])
        snapshot_header["images"] = [record for record, _ in sequential]
        snapshot = _snapshot_from_packet(snapshot_header, [blob for _, blob in sequential])
        self.assertEqual(snapshot.head_color_rgb.shape, (480, 640, 3))
        self.assertEqual(snapshot.hand_right_rgb.shape, (480, 640, 3))

    def test_quality_zero_still_forwards_original_payload(self):
        record, blob = sample_images()[0]
        result_record, result_blob = _model_input_image_record(record, blob, 0)
        self.assertIs(result_record, record)
        self.assertIs(result_blob, blob)


def benchmark():
    images = sample_images()
    def sequential():
        return [_model_input_image_record(record, blob, 98) for record, blob in images]
    with ThreadPoolExecutor(max_workers=2) as pool:
        def parallel():
            futures = [pool.submit(_model_input_image_record, record, blob, 98) for record, blob in images]
            return [future.result() for future in futures]
        assert sequential() == parallel()
        measurements = {"sequential_ms": [], "parallel_ms": []}
        for _ in range(20):
            for name, operation in (("sequential_ms", sequential), ("parallel_ms", parallel)):
                started = time.perf_counter_ns()
                operation()
                measurements[name].append((time.perf_counter_ns() - started) / 1e6)
    print(json.dumps(dict(opencv_threads=cv2.getNumThreads(), iterations=20,
                         median_ms={name: statistics.median(values) for name, values in measurements.items()},
                         jpeg_quality=98, target_size=[640, 480], byte_identical=True), indent=2))


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        unittest.main()
