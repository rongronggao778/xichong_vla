"""One-way arbitration takeover fence. No SDK imports or motion at import time."""
import importlib
import json
import os
from pathlib import Path
import threading
import time


class TakeoverBlocked(RuntimeError):
    pass


class TakeoverGate:
    def __init__(self, *, max_age_s=2.0, clock=time.monotonic, emit=lambda event: None):
        self.lock = threading.RLock()
        self.clock, self.emit, self.max_age_s = clock, emit, max_age_s
        self.last_seen = None
        self.status = None
        self.armed = False
        self.reason = None
        self.task_id = None

    def latch(self, reason):
        with self.lock:
            if self.reason is None:
                self.reason = reason
                self.emit({'event': 'policy_fenced', 'reason': reason, 'task_id': self.task_id})

    def observe(self, value, source_timestamp=None):
        if type(value) is not int or value not in (0, 1, 2, 3):
            self.latch('invalid arbitration state')
            raise TakeoverBlocked(self.reason)
        with self.lock:
            previous = self.status
            self.status, self.last_seen = value, self.clock()
            if self.armed and value in (1, 2):
                self.latch('VR_TAKEOVER' if value == 1 else 'OTHER_CONTROLLER')
            if previous != value:
                self.emit({'event': 'arbitration_state', 'value': value,
                           'source_timestamp_raw': source_timestamp})

    def check(self):
        with self.lock:
            if self.reason:
                raise TakeoverBlocked(self.reason)
            if self.last_seen is None or self.clock() - self.last_seen > self.max_age_s:
                if self.armed:
                    self.latch('arbitration feedback stale')
                raise TakeoverBlocked('fresh arbitration feedback required')
            if self.status not in (0, 3):
                raise TakeoverBlocked('VR or another controller owns robot')

    def arm(self, task_id=None):
        with self.lock:
            self.check()
            self.armed = True
            self.task_id = task_id
            self.emit({'event': 'policy_armed', 'task_id': task_id})

    def call(self, function, *args, **kwargs):
        # Serializes admission of every SDK write with takeover observation.
        # A previously started native call cannot be withdrawn by this fence.
        with self.lock:
            self.check()
            return function(*args, **kwargs)


class GuardedRobot:
    """Whitelist SDK read methods; fence every other callable, including holds."""
    READS = frozenset(('get_motion_control_status', 'get_joint_states',
        'get_end_state', 'get_whole_body_status', 'get_collision_detection_config'))

    def __init__(self, robot, gate):
        self.raw, self.gate = robot, gate

    def __getattr__(self, name):
        value = getattr(self.raw, name)
        if not callable(value) or name in self.READS:
            return value
        return lambda *a, **kw: self.gate.call(value, *a, **kw)


def message_class():
    override = os.environ.get('DAGGER_ACTION_SRC_MODULE')
    modules = [override] if override else [
        'fsm_msgs_pb.action_src_pb2',
        'action_src_msgs_pb.msg.ActionSrcState_pb2',
        'fsm_msgs_pb.msg.ActionSrcState_pb2',
        'action_src_msgs_pb.action_src_state_pb2',
        'fsm_msgs_pb.action_src_state_pb2',
    ]
    for name in modules:
        try:
            cls = getattr(importlib.import_module(name), 'ActionSrcState')
        except (ImportError, AttributeError):
            continue
        field = cls.DESCRIPTOR.fields_by_name.get('status')
        if field is not None and field.enum_type is not None:
            values = {v.name: v.number for v in field.enum_type.values}
            if values == {'IDLE': 0, 'TAKEOVER': 1, 'BACKWARD': 2, 'MODEL': 3}:
                return cls
        if field is not None and field.message_type is not None:
            value = field.message_type.fields_by_name.get('value')
            if value is not None and value.type in (5, 13):
                return cls
    raise RuntimeError('No verified ActionSrcState(status.value) protobuf. '
                       'Set DAGGER_ACTION_SRC_MODULE after inspecting installed schema.')


class ArbitrationMonitor:
    def __init__(self, dds, *, max_age_s=2.0, ready_timeout_s=5.0):
        self.path = Path('/tmp') / ('agi1_dagger_events_%s.jsonl' % os.getpid())
        self.stream = self.path.open('x', buffering=1)
        self.gate = TakeoverGate(max_age_s=max_age_s, emit=self.emit)
        self.node = dds.Node('agi4_dagger_takeover_%s' % os.getpid())
        cls = message_class()
        self.subscription = self.node.create_subscriber(
            '/arbitrator/action_src', cls, dds.GDKQoS(), self.receive)
        deadline = time.monotonic() + ready_timeout_s
        while self.gate.last_seen is None:
            if self.gate.reason or time.monotonic() >= deadline:
                raise RuntimeError('No valid arbitration feedback; DAgger motion blocked')
            time.sleep(0.02)
        self.gate.check()
        self.emit({'event': 'monitor_ready', 'protobuf': cls.DESCRIPTOR.full_name,
                   'max_age_s': max_age_s, 'events_path': str(self.path)})

    def emit(self, event):
        self.stream.write(json.dumps({**event, 'robot_monotonic_ns': time.monotonic_ns(),
            'robot_wall_time_ns': time.time_ns()}, ensure_ascii=False) + '\n')

    def receive(self, message, *_):
        try:
            status = message.status
            value = status.value if hasattr(status, 'value') else status
            self.gate.observe(int(value), getattr(message, 'timestamp', None))
        except Exception as error:
            self.gate.latch('arbitration callback failed: ' + str(error))

    def close(self):
        # Keep subscriber objects alive through SDK release. No SDK writes here.
        self.emit({'event': 'monitor_closed'})


class DaggerServiceMixin:
    def preflight(self, task_id):
        self.dagger_monitor.gate.check()
        return super().preflight(task_id)

    def activate(self, payload, owner):
        self.dagger_monitor.gate.arm(payload.get('task_id'))
        return super().activate(payload, owner)

    def before_publish(self):
        self.dagger_monitor.gate.check()
        return super().before_publish()

    def fail(self, message):
        # Never run a position-hold/mode-change recovery against VR control.
        self.dagger_monitor.gate.latch('executor fault: ' + message)
        from g2_groot_continuous_action_bridge import ContinuousActionService
        return ContinuousActionService.fail(self, message)

    def stop(self):
        gate = self.dagger_monitor.gate
        if gate.reason:
            from g2_groot_continuous_action_bridge import ContinuousActionService
            return ContinuousActionService.stop(self)
        return super().stop()

    def info(self):
        return {**super().info(), 'dagger_takeover': True,
                'dagger_events_path': str(self.dagger_monitor.path),
                'dagger_latched_reason': self.dagger_monitor.gate.reason}


if __name__ == '__main__':
    # Import/schema inspection only. Does not initialize GDK or subscribe.
    cls = message_class()
    print(cls.DESCRIPTOR.full_name)
