"""Real loopback socket tests; no executor, policy, broker or robot services."""
import json
from pathlib import Path
import socket
import sys
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "runtime"))
from agibot.tools.g2_executor_client import PersistentExecutorClient


class Server:
    def __init__(self, handlers):
        self.listener = socket.socket()
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind(("127.0.0.1", 0))
        self.listener.listen()
        self.listener.settimeout(2)
        self.port = self.listener.getsockname()[1]
        self.handlers = handlers
        self.connections = 0
        self.requests = []
        self.errors = []
        self.thread = threading.Thread(target=self.serve, daemon=True)

    def serve(self):
        try:
            for handler in self.handlers:
                connection, _ = self.listener.accept()
                self.connections += 1
                connection.settimeout(1)
                with connection, connection.makefile("rb") as stream:
                    handler(connection, stream, self)
        except BaseException as error:
            self.errors.append(error)
        finally:
            self.listener.close()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.thread.join(3)
        self.listener.close()
        if self.thread.is_alive():
            raise AssertionError("test server did not finish")
        if self.errors:
            raise self.errors[0]

    def receive(self, stream):
        request = json.loads(stream.readline())
        self.requests.append(request)
        return request


def close_after_read(connection, stream, server):
    server.receive(stream)


def info_reply(connection, stream, server):
    server.receive(stream)
    connection.sendall(b'{"status":"READY"}\n')


class PersistentExecutor1017Tests(unittest.TestCase):
    def test_multiple_requests_use_one_connection_and_fragmented_replies(self):
        def handler(connection, stream, server):
            for _ in range(3):
                request = server.receive(stream)
                for chunk in (b'{"op":', json.dumps(request["op"]).encode(), b'}', b'\n'):
                    connection.sendall(chunk)
        with Server([handler]) as server:
            with PersistentExecutorClient(server.port) as client:
                for op in ("info", "submit_window", "info"):
                    self.assertEqual(client.request({"op": op}), {"op": op})
                self.assertEqual(client.connection_count, 1)
            self.assertIsNone(client._connection)
        self.assertEqual(server.connections, 1)

    def test_lost_submit_ack_is_not_retried(self):
        with Server([close_after_read]) as server:
            with PersistentExecutorClient(server.port) as client:
                with self.assertRaises(ConnectionError):
                    client.request(dict(op="submit_window", sequence=0))
                self.assertEqual(client.connection_count, 1)
                self.assertEqual(client.info_reconnects, 0)
                self.assertIsNone(client._connection)
        self.assertEqual(server.requests, [dict(op="submit_window", sequence=0)])

    def test_all_non_info_operations_have_no_replay(self):
        for op in ("arm", "finish", "operator_confirm", "verify_stationary", "BENCHMARK_DATA"):
            with self.subTest(op=op), Server([close_after_read]) as server:
                with PersistentExecutorClient(server.port) as client:
                    with self.assertRaises(ConnectionError):
                        client.request({"op": op})
            self.assertEqual(server.requests, [{"op": op}])

    def test_info_disconnect_reconnects_once(self):
        with Server([close_after_read, info_reply]) as server:
            with PersistentExecutorClient(server.port) as client:
                self.assertEqual(client.request({"op": "info"}), {"status": "READY"})
                self.assertEqual(client.info_reconnects, 1)
                self.assertEqual(client.connection_count, 2)
        self.assertEqual(server.requests, [{"op": "info"}, {"op": "info"}])

    def test_info_reconnect_budget_is_bounded(self):
        with Server([close_after_read, close_after_read]) as server:
            with PersistentExecutorClient(server.port) as client:
                with self.assertRaises(ConnectionError):
                    client.request({"op": "info"})
                self.assertEqual(client.connection_count, 2)
        self.assertEqual(len(server.requests), 2)

    def test_partial_submit_ack_is_not_retried(self):
        def truncated(connection, stream, server):
            server.receive(stream)
            connection.sendall(b'{"status":"PEND')
        with Server([truncated]) as server:
            with PersistentExecutorClient(server.port) as client:
                with self.assertRaises(ConnectionError):
                    client.request({"op": "submit_window"})
        self.assertEqual(len(server.requests), 1)

    def test_submit_timeout_is_not_retried(self):
        released = threading.Event()
        def no_reply(connection, stream, server):
            server.receive(stream)
            released.wait(1)
        with Server([no_reply]) as server:
            try:
                with PersistentExecutorClient(server.port, timeout_s=.02) as client:
                    with self.assertRaises(TimeoutError):
                        client.request({"op": "submit_window"})
            finally:
                released.set()
        self.assertEqual(len(server.requests), 1)

    def test_malformed_info_is_not_retried(self):
        def malformed(connection, stream, server):
            server.receive(stream)
            connection.sendall(b'not-json\n')
        with Server([malformed]) as server:
            with PersistentExecutorClient(server.port) as client:
                with self.assertRaises(ValueError):
                    client.request({"op": "info"})
                self.assertIsNone(client._connection)
        self.assertEqual(len(server.requests), 1)

    def test_context_is_lazy_and_explicit_close_is_idempotent(self):
        client = PersistentExecutorClient(12345)
        with client:
            self.assertEqual(client.connection_count, 0)
        client.close()
        self.assertIsNone(client._connection)

    def test_invalid_endpoint_and_payload_fail_before_connection(self):
        for kwargs in (dict(port=True), dict(port=0), dict(port=12, host="10.20.17.77"),
                       dict(port=12, timeout_s=float("nan"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PersistentExecutorClient(**kwargs)
        client = PersistentExecutorClient(12345)
        for request in ({}, {"op": ""}, {"op": "submit_window", "value": float("nan")}):
            with self.assertRaises(ValueError):
                client.request(request)
        self.assertEqual(client.connection_count, 0)


if __name__ == "__main__":
    unittest.main()
