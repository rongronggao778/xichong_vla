"""Production executor framing over disposable loopback TCP; no robot services."""

import ast
from contextlib import contextmanager
import json
from pathlib import Path
import socket
import socketserver
import threading
import unittest

from test_operator_placement_gate_1017 import actual_progress


SCRIPT = Path(__file__).parent / "runtime/agibot/robot/g2_groot_continuous.py"


def frame_handler():
    tree = ast.parse(SCRIPT.read_text())
    nodes = [node for node in tree.body
             if (isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id in (
                     "EXECUTOR_MAX_FRAME_BYTES", "EXECUTOR_IDLE_TIMEOUT_S"
                 ) for target in node.targets))
             or (isinstance(node, ast.FunctionDef) and node.name == "serve_executor_frames")]
    namespace = dict(socket=socket, json=json)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(SCRIPT), "exec"), namespace)
    return namespace["serve_executor_frames"]


@contextmanager
def tcp_executor(dispatch, idle_timeout_s=.5):
    serve_frames = frame_handler()
    connections, nodelay = [], []
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            connections.append(self.client_address)
            def checked_dispatch(request):
                nodelay.append(self.connection.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
                return dispatch(request)
            serve_frames(self.connection, self.rfile, self.wfile, checked_dispatch,
                         idle_timeout_s=idle_timeout_s)
    class Server(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True
    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=.01), daemon=True)
        thread.start()
        try:
            yield server.server_address, connections, nodelay
        finally:
            server.shutdown()
            thread.join(timeout=1)


def wire(request):
    return json.dumps(request, separators=(",", ":")).encode() + b"\n"


class ExecutorStreamTests(unittest.TestCase):
    def test_multiple_sequential_calls_reuse_one_connection_with_nodelay(self):
        calls = []
        with tcp_executor(lambda request: calls.append(request) or dict(status="OK", op=request["op"])) as (address, connections, nodelay):
            with socket.create_connection(address, timeout=1) as peer, peer.makefile("rb") as reader:
                for operation in ("info", "submit_window", "info"):
                    peer.sendall(wire(dict(op=operation)))
                    self.assertEqual(json.loads(reader.readline())["op"], operation)
        self.assertEqual([request["op"] for request in calls], ["info", "submit_window", "info"])
        self.assertEqual(len(connections), 1)
        self.assertEqual(nodelay, [1, 1, 1])

    def test_pipelined_frames_preserve_order_and_reply_boundaries(self):
        calls = []
        with tcp_executor(lambda request: calls.append(request["sequence"]) or dict(sequence=request["sequence"])) as (address, _, _):
            with socket.create_connection(address, timeout=1) as peer, peer.makefile("rb") as reader:
                peer.sendall(b"".join(wire(dict(op="info", sequence=i)) for i in range(4)))
                self.assertEqual([json.loads(reader.readline())["sequence"] for _ in range(4)], [0, 1, 2, 3])
        self.assertEqual(calls, [0, 1, 2, 3])

    def test_half_frame_is_not_dispatched_until_newline_arrives(self):
        calls = []
        with tcp_executor(lambda request: calls.append(request) or dict(status="OK")) as (address, _, _):
            with socket.create_connection(address, timeout=1) as peer:
                peer.sendall(b'{"op":"submit_')
                peer.settimeout(.03)
                with self.assertRaises(TimeoutError):
                    peer.recv(1)
                self.assertEqual(calls, [])
                peer.sendall(b'window","sequence":7}\n')
                peer.settimeout(1)
                with peer.makefile("rb") as reader:
                    self.assertEqual(json.loads(reader.readline())["status"], "OK")
        self.assertEqual(calls, [dict(op="submit_window", sequence=7)])

    def test_exact_65536_byte_frame_is_accepted(self):
        calls = []
        prefix, suffix = b'{"op":"info","pad":"', b'"}\n'
        frame = prefix + b"x" * (65536 - len(prefix) - len(suffix)) + suffix
        self.assertEqual(len(frame), 65536)
        with tcp_executor(lambda request: calls.append(request) or dict(status="OK")) as (address, _, _):
            with socket.create_connection(address, timeout=1) as peer, peer.makefile("rb") as reader:
                peer.sendall(frame)
                self.assertEqual(json.loads(reader.readline())["status"], "OK")
        self.assertEqual(len(calls), 1)

    def test_oversized_frame_closes_without_dispatch_or_tail_recovery(self):
        calls = []
        with tcp_executor(lambda request: calls.append(request) or dict(status="OK")) as (address, _, _):
            with socket.create_connection(address, timeout=1) as peer, peer.makefile("rb") as reader:
                peer.sendall(b'{"op":"submit_window","pad":"' + b"x" * 65536 + b'"}\n')
                self.assertEqual(json.loads(reader.readline())["status"], "ERROR")
                try:
                    self.assertEqual(reader.readline(), b"")
                except ConnectionResetError:
                    pass
        self.assertEqual(calls, [])

    def test_eof_mid_frame_never_dispatches(self):
        calls = []
        with tcp_executor(lambda request: calls.append(request) or dict(status="OK")) as (address, _, _):
            with socket.create_connection(address, timeout=1) as peer, peer.makefile("rb") as reader:
                peer.sendall(b'{"op":"submit_window"')
                peer.shutdown(socket.SHUT_WR)
                self.assertEqual(json.loads(reader.readline())["status"], "ERROR")
                self.assertEqual(reader.readline(), b"")
        self.assertEqual(calls, [])

    def test_invalid_complete_json_and_nonobject_do_not_desynchronize_next_frame(self):
        calls = []
        with tcp_executor(lambda request: calls.append(request) or dict(status="OK")) as (address, _, _):
            with socket.create_connection(address, timeout=1) as peer, peer.makefile("rb") as reader:
                peer.sendall(b'broken-json\n[]\n' + wire(dict(op="info")))
                self.assertEqual([json.loads(reader.readline())["status"] for _ in range(3)],
                                 ["ERROR", "ERROR", "OK"])
        self.assertEqual(calls, [dict(op="info")])

    def test_idle_timeout_closes_connection_without_dispatch(self):
        calls = []
        with tcp_executor(lambda request: calls.append(request), idle_timeout_s=.04) as (address, _, _):
            with socket.create_connection(address, timeout=1) as peer:
                self.assertEqual(peer.recv(1), b"")
        self.assertEqual(calls, [])

    def test_disconnect_after_dispatch_never_replays_request(self):
        calls, dispatched = [], threading.Event()
        def dispatch(request):
            calls.append(request)
            dispatched.set()
            return dict(status="PENDING")
        with tcp_executor(dispatch) as (address, _, _):
            peer = socket.create_connection(address, timeout=1)
            peer.sendall(wire(dict(op="submit_window", sequence=3)))
            self.assertTrue(dispatched.wait(timeout=1))
            peer.close()
            with socket.create_connection(address, timeout=1) as next_peer, next_peer.makefile("rb") as reader:
                next_peer.sendall(wire(dict(op="info")))
                self.assertEqual(json.loads(reader.readline())["status"], "PENDING")
        self.assertEqual([request["op"] for request in calls], ["submit_window", "info"])

    def test_production_progress_rejects_duplicate_on_same_connection(self):
        progress = actual_progress()
        accepted = []
        def dispatch(request):
            progress.accept(request, "TEST_CLOCK")
            accepted.append(request["sequence"])
            progress.finish(verified=False, skipped=True)
            return dict(status="PENDING")
        payload = dict(op="submit_window", robot_id="G2A0104C300331", clock_domain="TEST_CLOCK",
                       sequence=0, observation_ns=100, source_pose=[0, 0, 1, 0, 0, 0, 1],
                       targets=[[0, 0, 1, 0, 0, 0, 1, 0]] * 16)
        with tcp_executor(dispatch) as (address, _, _):
            with socket.create_connection(address, timeout=1) as peer, peer.makefile("rb") as reader:
                peer.sendall(wire(payload) + wire(payload))
                self.assertEqual(json.loads(reader.readline())["status"], "PENDING")
                error = json.loads(reader.readline())
                self.assertEqual(error["status"], "ERROR")
                self.assertIn("duplicate/out-of-order", error["error"])
        self.assertEqual(accepted, [0])
        self.assertEqual(progress.completed, 0)


if __name__ == "__main__":
    unittest.main()
