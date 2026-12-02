import threading
import unittest
import sys
import types
from unittest.mock import patch
from dagger_takeover import TakeoverGate, TakeoverBlocked, GuardedRobot, DaggerServiceMixin


class GateTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.events = []
        self.g = TakeoverGate(clock=lambda: self.now, emit=self.events.append)

    def test_no_feedback_blocks(self):
        with self.assertRaises(TakeoverBlocked): self.g.arm()

    def test_model_then_vr_latches(self):
        self.g.observe(3, 123); self.g.arm(); self.g.observe(1, 124)
        self.assertEqual(self.g.reason, 'VR_TAKEOVER')
        self.g.observe(3, 125)
        with self.assertRaises(TakeoverBlocked): self.g.arm()

    def test_vr_before_task_blocks_without_arming(self):
        self.g.observe(1)
        with self.assertRaises(TakeoverBlocked): self.g.arm()
        self.assertFalse(self.g.armed)

    def test_other_controller_latches(self):
        self.g.observe(3); self.g.arm(); self.g.observe(2)
        self.assertEqual(self.g.reason, 'OTHER_CONTROLLER')

    def test_stale_feedback_fences_all_future_writes(self):
        self.g.observe(3); self.g.arm(); self.now += 3
        with self.assertRaises(TakeoverBlocked): self.g.call(lambda: None)
        self.g.observe(3)
        with self.assertRaises(TakeoverBlocked): self.g.check()

    def test_invalid_enum(self):
        with self.assertRaises(TakeoverBlocked): self.g.observe(99)

    def test_all_sdk_writes_blocked_after_vr(self):
        calls = []
        class Robot:
            def trajectory_tracking_control(self): calls.append('trajectory')
            def joint_control_request(self): calls.append('hold')
            def set_control_mode(self): calls.append('mode')
            def get_joint_states(self): return 'readable'
        robot = GuardedRobot(Robot(), self.g)
        self.g.observe(3); self.g.arm(); robot.trajectory_tracking_control()
        self.g.observe(1)
        for method in (robot.trajectory_tracking_control, robot.joint_control_request, robot.set_control_mode):
            with self.assertRaises(TakeoverBlocked): method()
        self.assertEqual(calls, ['trajectory'])
        self.assertEqual(robot.get_joint_states(), 'readable')

    def test_inflight_call_is_not_claimed_cancelled(self):
        entered, release, observed = threading.Event(), threading.Event(), threading.Event()
        self.g.observe(3); self.g.arm()
        def sdk(): entered.set(); release.wait(2)
        publish = threading.Thread(target=lambda: self.g.call(sdk))
        def takeover(): self.g.observe(1); observed.set()
        publish.start(); self.assertTrue(entered.wait(1))
        watcher = threading.Thread(target=takeover); watcher.start()
        self.assertFalse(observed.wait(.02))
        release.set(); publish.join(2); watcher.join(2)
        self.assertTrue(observed.is_set())
        with self.assertRaises(TakeoverBlocked): self.g.call(sdk)

    def test_takeover_stop_bypasses_original_hold_and_mode_changes(self):
        calls = []
        class Original:
            def stop(self): calls.append('original_hold')
        class PublisherOnly:
            def stop(self): calls.append('stop_publisher')
        class Service(DaggerServiceMixin, Original): pass
        service = Service()
        service.dagger_monitor = types.SimpleNamespace(gate=self.g)
        self.g.observe(3); self.g.arm(); self.g.observe(1)
        module = types.SimpleNamespace(ContinuousActionService=PublisherOnly)
        with patch.dict(sys.modules, {'g2_groot_continuous_action_bridge': module}):
            service.stop()
        self.assertEqual(calls, ['stop_publisher'])

    def test_executor_error_blocks_writes_before_cleanup(self):
        calls = []
        class PublisherOnly:
            def fail(self, message): calls.append(message)
        class Service(DaggerServiceMixin): pass
        service = Service(); service.dagger_monitor = types.SimpleNamespace(gate=self.g)
        self.g.observe(3); self.g.arm()
        module = types.SimpleNamespace(ContinuousActionService=PublisherOnly)
        with patch.dict(sys.modules, {'g2_groot_continuous_action_bridge': module}):
            service.fail('feedback changed')
        self.assertEqual(calls, ['feedback changed'])
        with self.assertRaises(TakeoverBlocked): self.g.call(lambda: self.fail('must not run'))


if __name__ == '__main__': unittest.main()
