"""Startup configuration readback and latched live status checks.

The configuration is a startup snapshot, not timestamped live telemetry. This
session assumes no other controller changes the protection configuration. The
selected inference profile determines whether native collision detection must
be enabled or disabled. No setters or resets are used here.
"""
from dataclasses import dataclass
import threading


@dataclass(frozen=True)
class CollisionConfiguration:
    is_enabled: bool
    sensitivity: int
    checkout_timeout_ms: int
    verification_scope: str = "startup_readback"


class MonitoredRobot:
    def __init__(self, robot, native_collision_required=True):
        self.robot = robot
        self.native_collision_required = bool(native_collision_required)
        self._configuration = None
        self._fault = None
        self._lock = threading.RLock()

    def __getattr__(self, name):
        return getattr(self.robot, name)

    def get_collision_detection_config(self):
        with self._lock:
            if self._fault:
                raise RuntimeError(self._fault)
            if self._configuration is None:
                try:
                    config = self.robot.get_collision_detection_config()
                    checked = CollisionConfiguration(bool(config.is_enabled), int(config.sensitivity), int(config.checkout_timeout_ms))
                    if (
                        checked.is_enabled != self.native_collision_required
                        or checked.sensitivity != 3
                        or checked.checkout_timeout_ms <= 0
                    ):
                        raise RuntimeError(f"collision protection startup readback invalid: {checked}")
                    self._configuration = checked
                except Exception as error:
                    self._fault = f"collision configuration startup failure: {error}"
                    raise RuntimeError(self._fault) from error
            return self._configuration

    def get_motion_control_status(self):
        with self._lock:
            if self._fault:
                raise RuntimeError(self._fault)
            status = self.robot.get_motion_control_status()
            if ((int(status.mode), int(status.control_mode), int(status.error_code)) != (1, 1, 0)
                    or str(status.error_msg) or list(status.collision_pairs_1) or list(status.collision_pairs_2)):
                self._fault = (f"native collision/mode/error latched: {status.mode}/{status.control_mode}/"
                               f"{status.error_code}: {status.error_msg}; "
                               f"pairs={list(status.collision_pairs_1)},{list(status.collision_pairs_2)}")
                raise RuntimeError(self._fault)
            return status

    def close_monitor(self):
        # No extra DDS node, callback, polling thread or shutdown order to manage.
        pass
