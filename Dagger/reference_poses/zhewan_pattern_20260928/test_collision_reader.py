"""Missing or stale configuration must never authorize a monitor tick."""
import unittest
from types import SimpleNamespace

import run_agi1_inference
from agibot.tools.g2_collision_config_reader import ConfigSample, CollisionConfigNotFresh, CollisionConfigReader
from agibot.tools.g2_continuous_contract import StationaryHold
from agibot.robot.g2_abs_joint_micro_test import wait_fresh_feedback
from unittest.mock import Mock


class CollisionReaderTests(unittest.TestCase):
    def test_shutdown_detaches_native_node_callback_before_releasing_handles(self):
        internal = Mock()
        node = SimpleNamespace(subs={"response": (internal, None, None, False)},
                               list_subscriber=[object()], list_publisher=[object()])
        reader = CollisionConfigReader.__new__(CollisionConfigReader)
        reader.stop = Mock()
        reader.thread = Mock()
        reader.thread.is_alive.return_value = False
        reader.node = node
        reader.subscriber = reader.publisher = object()
        reader.close()
        replacement = internal.register_python_callback.call_args.args[0]
        self.assertIsNone(replacement.__closure__)
        self.assertEqual(replacement("response"), 0)
        self.assertEqual(node.subs, {})
        self.assertEqual(node.list_subscriber, [])
        self.assertIsNone(reader.node)

    def test_startup_waits_for_actual_fresh_reply(self):
        reader = Mock(side_effect=[CollisionConfigNotFresh("not ready"), "fresh"])
        self.assertEqual(wait_fresh_feedback(reader), "fresh")
        self.assertEqual(reader.call_count, 2)

    def test_startup_wait_is_bounded_and_faults_are_not_retried(self):
        with self.assertRaises(CollisionConfigNotFresh):
            wait_fresh_feedback(Mock(side_effect=CollisionConfigNotFresh("stale")), timeout_s=0)
        reader = Mock(side_effect=RuntimeError("collision protection changed"))
        with self.assertRaises(RuntimeError):
            wait_fresh_feedback(reader)
        self.assertEqual(reader.call_count, 1)

    def test_stationary_monitor_still_stops_on_100ms_gap(self):
        hold = StationaryHold(300)
        for i in range(40):
            hold.observe(i + 1, i * 10_000_000)
        self.assertTrue(hold.ready)
        with self.assertRaisesRegex(RuntimeError, "100 ms"):
            hold.observe(41, 491_000_000)

    def test_missing_and_stale_fail_closed(self):
        sample = ConfigSample()
        with self.assertRaises(RuntimeError):
            sample.read(1)
        value = SimpleNamespace(is_enabled=True, sensitivity=3)
        sample.accept(100, 0, value)
        self.assertIs(sample.read(100_000_100), value)
        with self.assertRaises(RuntimeError):
            sample.read(100_000_101)
        with self.assertRaises(RuntimeError):
            sample.read(99)

    def test_request_age_not_response_arrival_controls_freshness(self):
        sample = ConfigSample()
        sample.accept(1, 0, object())
        with self.assertRaises(RuntimeError):
            sample.read(200_000_000)

    def test_late_reply_cannot_hide_disabled_configuration(self):
        sample = ConfigSample()
        sample.accept(200, 0, SimpleNamespace(is_enabled=False))
        sample.accept(100, 0, SimpleNamespace(is_enabled=True))
        self.assertFalse(sample.read(300).is_enabled)

    def test_service_error_cannot_reuse_previous_success(self):
        sample = ConfigSample()
        sample.accept(100, 0, object())
        sample.accept(200, 1, None)
        with self.assertRaisesRegex(RuntimeError, "service failed"):
            sample.read(300)


if __name__ == "__main__":
    unittest.main()
