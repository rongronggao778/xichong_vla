"""Persistent loopback executor transport with no mutation replay."""

import ipaddress
import json
import math
import socket
import threading
import time


MAX_RESPONSE_BYTES = 1_000_000


class PersistentExecutorClient:
    """Reuse one SSH-forwarded stream; only read-only info may retry once.

    Every other operation, including unknown operations, is sent at most once.
    Lost or malformed acknowledgements close the connection and propagate to
    the caller. Reconnecting never resends a mutation or substitutes a receipt.
    """

    def __init__(self, port, *, host="127.0.0.1", timeout_s=3.0):
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("invalid executor port")
        if not ipaddress.ip_address(host).is_loopback:
            raise ValueError("executor client must connect to loopback")
        if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid executor timeout")
        self.host, self.port, self.timeout_s = host, port, float(timeout_s)
        self._connection = None
        self._stream = None
        self._lock = threading.Lock()
        self.connection_count = 0
        self.info_reconnects = 0
        self.last_request_timing_ms = {}

    def _close(self):
        stream, connection = self._stream, self._connection
        self._stream = self._connection = None
        try:
            if stream is not None:
                stream.close()
        finally:
            if connection is not None:
                connection.close()

    def close(self):
        with self._lock:
            self._close()

    def _connect(self):
        if self._connection is None:
            connection = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
            try:
                connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                connection.settimeout(self.timeout_s)
                stream = connection.makefile("rb")
            except BaseException:
                connection.close()
                raise
            self._connection, self._stream = connection, stream
            self.connection_count += 1

    def connect(self):
        with self._lock:
            self._connect()
        return self

    def __enter__(self):
        # Lazy entry preserves the caller's bounded startup wait when the
        # executor listener has not started yet. An explicit info roundtrip
        # establishes the complete SSH channel before fresh capture.
        return self

    def __exit__(self, *_args):
        self.close()

    def request(self, payload):
        if not isinstance(payload, dict) or not isinstance(payload.get("op"), str) or not payload["op"]:
            raise ValueError("executor request requires an operation")
        wire = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        # Only this explicit read-only operation may be replayed. Unknown ops
        # default to mutation semantics; never infer safety from their names.
        attempts = 2 if payload["op"] == "info" else 1
        with self._lock:
            started = time.monotonic()
            for attempt in range(attempts):
                try:
                    self._connect()
                    self._connection.sendall(wire)
                    reply = self._stream.readline(MAX_RESPONSE_BYTES + 1)
                    if not reply.endswith(b"\n"):
                        if len(reply) > MAX_RESPONSE_BYTES:
                            raise ValueError("executor response is too large")
                        raise ConnectionError("executor acknowledgement truncated or connection closed")
                    if len(reply) > MAX_RESPONSE_BYTES:
                        raise ValueError("executor response is too large")
                    result = json.loads(reply)
                    if not isinstance(result, dict):
                        raise ValueError("executor response must be a JSON object")
                    self.last_request_timing_ms = dict(
                        roundtrip_ms=(time.monotonic() - started) * 1000,
                        info_reconnects=float(attempt),
                    )
                    return result
                except (OSError, ConnectionError):
                    self._close()
                    if attempt + 1 >= attempts:
                        raise
                    self.info_reconnects += 1
                except BaseException:
                    self._close()
                    raise

    __call__ = request
