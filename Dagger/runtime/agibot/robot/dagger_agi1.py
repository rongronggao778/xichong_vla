"""Spawn-safe AGI1 publication fence; preserves the existing collision watchdog."""
from dagger_takeover import ArbitrationMonitor, GuardedRobot, TakeoverBlocked


class SharedFence:
    def __init__(self, lock, takeover, stop):
        self.lock, self.takeover, self.stop = lock, takeover, stop

    def block(self):
        with self.lock:
            self.takeover.set()
            self.stop.set()

    def call(self, function, *args, **kwargs):
        with self.lock:
            if self.takeover.is_set() or self.stop.is_set():
                raise TakeoverBlocked('DAGGER_SESSION_FENCED')
            return function(*args, **kwargs)


def monitor(dds, fence):
    observer = ArbitrationMonitor(dds)
    emit = observer.gate.emit
    def event(record):
        if record.get('event') == 'policy_fenced':
            fence.block()
        emit(record)
    observer.gate.emit = event
    return observer


class CheckedFence:
    def __init__(self, shared, gate):
        self.shared, self.gate = shared, gate

    def call(self, function, *args, **kwargs):
        self.gate.check()
        return self.shared.call(function, *args, **kwargs)
