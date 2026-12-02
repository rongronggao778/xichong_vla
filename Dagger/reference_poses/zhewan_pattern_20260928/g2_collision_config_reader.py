"""Nonblocking collision-config reads with a 100 ms request-age deadline.

Only GET requests are published. No setters, controller resets or motion APIs.
The monitor never waits for an RPC; missing/stale/failed responses fail closed.
"""
import threading
import time
from types import SimpleNamespace
import uuid
import weakref


class CollisionConfigNotFresh(RuntimeError):
    """Retryable only before arming; always fatal during execution."""


class ConfigSample:
    def __init__(self):
        self.value = None
        self.request_ns = None
        self.error = None

    def accept(self, request_ns, result, config):
        if self.request_ns is not None and request_ns <= self.request_ns:
            return
        self.request_ns = request_ns
        self.error = None if result == 0 else "collision configuration service failed"
        self.value = config if result == 0 else None

    def read(self, now_ns):
        if self.error:
            raise RuntimeError(self.error)
        if self.request_ns is None or not 0 <= now_ns - self.request_ns <= 100_000_000:
            raise CollisionConfigNotFresh("collision configuration missing/stale (>100 ms request age)")
        if self.value is None:
            raise CollisionConfigNotFresh("collision configuration missing")
        return self.value


class CollisionConfigReader:
    def __init__(self):
        from agibot_gdk import dds
        import mc_msgs_pb.mc_service_pb2 as m
        from genie_msgs_pb.msg.CommonRequest_pb2 import CommonRequest

        self.request_type = CommonRequest
        self.sample = ConfigSample()
        self.lock = threading.Lock()
        self.pending = {}
        self.stop = threading.Event()
        self.node = dds.Node("groot_collision_reader_" + uuid.uuid4().hex[:8])
        qos = dds.GDKQoS()
        owner = weakref.ref(self)

        def receive(reply, *_):
            reader = owner()
            if reader is not None and not reader.stop.is_set():
                reader.receive(reply)

        self.subscriber = self.node.create_subscriber(
            "/MotionControlService/GetCollisionDetectionConfig/response",
            m.GetCollisionDetectionConfigResponse, qos, receive,
        )
        self.publisher = self.node.create_publisher(
            "/MotionControlService/GetCollisionDetectionConfig/request", CommonRequest, qos,
        )
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()

    def receive(self, reply, *_):
        with self.lock:
            sent = self.pending.pop(reply.uuid, None)
            if sent is None:
                return
            c = reply.config
            value = SimpleNamespace(
                is_enabled=bool(c.is_enable), sensitivity=int(c.sensitivity),
                enable_dynamic_threshold=bool(c.enable_dynamic_threshold),
                checkout_timeout_ms=int(c.checkout_time_out_ms),
            )
            self.sample.accept(sent, int(reply.result), value)

    def poll(self):
        try:
            while not self.stop.is_set():
                request = self.request_type(uuid=str(uuid.uuid4()))
                now = time.monotonic_ns()
                with self.lock:
                    self.pending = {k: v for k, v in self.pending.items() if now - v <= 100_000_000}
                    self.pending[request.uuid] = now
                self.publisher.publish(request)
                self.stop.wait(.02)
        except Exception as error:
            with self.lock:
                self.sample.error = f"collision configuration polling failed: {error}"

    def read(self):
        with self.lock:
            return self.sample.read(time.monotonic_ns())

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("collision configuration poller failed to stop")
        # Dispose native DDS handles before gdk_release. Keeping their Python
        # callback alive across global DDS shutdown can deadlock finalization.
        time.sleep(.05)  # Drain already-published responses while Python callbacks can run.
        # GDK Node.create_subscriber installs an internal lambda capturing the
        # Node itself (Node -> native subscriber -> lambda -> Node). Break that
        # SDK cycle while DDS is still running, not during interpreter teardown.
        node = self.node
        if node is not None:
            for internal, *_ in list(node.subs.values()):
                internal.register_python_callback(lambda *_: 0)
            node.subs.clear()
            node.list_subscriber.clear()
            node.list_publisher.clear()
        self.subscriber = None
        self.publisher = None
        self.node = None


class MonitoredRobot:
    def __init__(self, robot):
        self.robot = robot
        self.collision_reader = CollisionConfigReader()

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def get_collision_detection_config(self):
        return self.collision_reader.read()

    def close_monitor(self):
        self.collision_reader.close()
