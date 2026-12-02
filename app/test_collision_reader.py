"""zhewan-style startup readback plus persistent native fault latch."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import run_agi1_inference
from agibot.tools.g2_collision_config_reader import MonitoredRobot
from agibot.tools.g2_continuous_contract import (
    StationaryHold,
    controller_reported_collision,
    watchdog_failure_reason,
)


def status(**changes):
    return SimpleNamespace(**dict(dict(mode=1, control_mode=1, error_code=0, error_msg='', collision_pairs_1=[], collision_pairs_2=[]), **changes))


class CollisionReaderTests(unittest.TestCase):
    def robot(self):
        raw = Mock()
        raw.get_motion_control_status.return_value = status()
        raw.get_collision_detection_config.return_value = SimpleNamespace(is_enabled=True, sensitivity=3, checkout_timeout_ms=5)
        return raw, MonitoredRobot(raw)

    def test_configuration_read_once_status_read_each_tick(self):
        raw, robot = self.robot()
        for _ in range(100):
            self.assertTrue(robot.get_collision_detection_config().is_enabled)
            robot.get_motion_control_status()
        raw.get_collision_detection_config.assert_called_once()
        self.assertEqual(raw.get_motion_control_status.call_count, 100)
        self.assertEqual(robot.get_collision_detection_config().verification_scope, 'startup_readback')

    def test_disabled_protection_prevents_start(self):
        raw, robot = self.robot()
        raw.get_collision_detection_config.return_value.is_enabled = False
        with self.assertRaises(RuntimeError):
            robot.get_collision_detection_config()
        raw.get_collision_detection_config.return_value.is_enabled = True
        with self.assertRaises(RuntimeError):
            robot.get_collision_detection_config()

    def test_disabled_profile_accepts_disabled_startup_readback(self):
        raw, _ = self.robot()
        raw.get_collision_detection_config.return_value.is_enabled = False
        robot = MonitoredRobot(raw, native_collision_required=False)
        self.assertFalse(robot.get_collision_detection_config().is_enabled)
        raw.get_collision_detection_config.return_value.is_enabled = True
        self.assertFalse(robot.get_collision_detection_config().is_enabled)
        raw.get_collision_detection_config.assert_called_once()

    def test_collision_pairs_and_controller_errors_latch(self):
        for change in (dict(collision_pairs_1=['collision']), dict(error_code=1), dict(mode=0), dict(control_mode=3), dict(error_msg='fault')):
            raw, robot = self.robot()
            robot.get_collision_detection_config()
            raw.get_motion_control_status.return_value = status(**change)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                robot.get_motion_control_status()
            raw.get_motion_control_status.return_value = status()
            with self.assertRaises(RuntimeError):
                robot.get_motion_control_status()

    def test_configuration_read_failure_is_not_hidden(self):
        raw, robot = self.robot()
        raw.get_collision_detection_config.side_effect = TimeoutError('RPC timeout')
        with self.assertRaises(RuntimeError):
            robot.get_collision_detection_config()

    def test_stationary_monitor_deadline_is_unchanged(self):
        hold = StationaryHold(300)
        for i in range(40):
            hold.observe(i+1, i*10_000_000)
        self.assertTrue(hold.ready)
        with self.assertRaisesRegex(RuntimeError, '250 ms'):
            hold.observe(41, 651_000_000)

    def test_watchdog_uses_action_deadline_during_blocking_gdk_motion(self):
        guard = dict(
            heartbeat_ns=1_000_000_000,
            deadline_ns=7_000_000_000,
            state="EXECUTING",
        )
        self.assertIsNone(watchdog_failure_reason(guard, 4_000_000_000, 250))
        self.assertEqual(
            watchdog_failure_reason(guard, 7_000_000_001, 250),
            "local execution/session deadline expired",
        )

    def test_watchdog_keeps_short_heartbeat_limit_while_idle(self):
        guard = dict(
            heartbeat_ns=1_000_000_000,
            deadline_ns=7_000_000_000,
            state="READY",
        )
        self.assertEqual(
            watchdog_failure_reason(guard, 1_250_000_001, 250),
            "monitor heartbeat expired",
        )

    def test_only_explicit_native_collision_is_classified_as_collision(self):
        self.assertTrue(controller_reported_collision("Collision detected; pairs=[],[]"))
        self.assertTrue(controller_reported_collision("fault; pairs=['arm'],[]"))
        self.assertFalse(
            controller_reported_collision(
                "native collision/mode/error latched: 0/1/0: ; pairs=[],[]"
            )
        )
        self.assertFalse(controller_reported_collision("local execution/session deadline expired"))


if __name__ == '__main__':
    unittest.main()
