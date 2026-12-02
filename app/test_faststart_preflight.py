"""Fresh START checks over a reused, fake SDK channel; no robot/network calls."""
import ast
import importlib.util
from pathlib import Path
import queue
import sys
import threading
import time
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).parent / "runtime/agibot/robot"


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


preflight = load("g2_prepare_xichong_agi1")
gate_module = load("g2_faststart_preflight_gate")


def healthy(**changes):
    value = dict(mode=1, control_mode=1, error_code=0, error_msg="",
                 collision_pairs_1=[], collision_pairs_2=[])
    value.update(changes)
    return types.SimpleNamespace(**value)


def collision(**changes):
    value = dict(is_enable=False, sensitivity=3,
                 enable_dynamic_threshold=False, checkout_time_out_ms=5)
    value.update(changes)
    return types.SimpleNamespace(**value)


class ControllerCheckTests(unittest.TestCase):
    def setUp(self):
        self.state = healthy()
        self.robot = Mock()
        self.robot.get_motion_control_status.side_effect = lambda: self.state
        self.responses = [collision(), collision(), collision()]
        self.rpc = Mock(side_effect=lambda *_: types.SimpleNamespace(config=self.responses.pop(0)))

    def check(self, **kwargs):
        return preflight.check_controller(
            self.robot, self.rpc, "get", "set", "stop", types.SimpleNamespace,
            types.SimpleNamespace, **kwargs)

    def test_healthy_prepare_keeps_all_three_fresh_collision_reads(self):
        result = self.check()
        self.assertEqual(result["status"], "PASS_PREPARED_CONTROLLER")
        self.assertEqual(self.rpc.call_count, 3)
        self.assertTrue(all(c.args[0] == "get" for c in self.rpc.call_args_list))
        self.assertEqual(self.robot.get_motion_control_status.call_count, 3)
        self.robot.set_control_mode.assert_not_called()
        self.robot.clear_motion_control_error.assert_not_called()
        self.assertEqual(result["stationary_samples"], 0)
        self.assertTrue(result["collision_configuration_preserved"])

    def test_changed_collision_configuration_fails_instead_of_using_cached_reply(self):
        self.responses[2] = collision(is_enable=True)
        with self.assertRaisesRegex(AssertionError, "changed during preflight"):
            self.check()

    def test_native_collision_error_remains_a_failure_without_clear(self):
        self.state = healthy(error_code=9, error_msg="collision detected")
        with self.assertRaisesRegex(RuntimeError, "native collision remains"):
            self.check()
        self.robot.clear_motion_control_error.assert_not_called()

    def test_collision_pairs_remain_rejected(self):
        self.state = healthy(collision_pairs_1=["arm_r"])
        with self.assertRaises(AssertionError):
            self.check()
        self.robot.clear_motion_control_error.assert_not_called()

    def test_original_noncollision_error_recovery_is_retained(self):
        self.state = healthy(error_code=7, error_msg="temporary controller error")
        def clear():
            self.state = healthy()
            return 0
        self.robot.clear_motion_control_error.side_effect = clear
        with patch.object(preflight.time, "sleep"):
            result = self.check()
        self.assertEqual(result["status"], "PASS_PREPARED_CONTROLLER")
        self.robot.clear_motion_control_error.assert_called_once_with()

    def test_original_position_mode_transition_is_retained(self):
        self.state = healthy(control_mode=3)
        def change(mode):
            self.state.control_mode = mode
            return 0
        self.robot.set_control_mode.side_effect = change
        with patch.object(preflight.time, "sleep"):
            result = self.check()
        self.assertEqual(result["status"], "PASS_PREPARED_CONTROLLER")
        self.robot.set_control_mode.assert_called_once_with(1)

    def test_standalone_start_retains_five_fresh_stationary_samples(self):
        self.responses.append(collision())
        self.robot.get_joint_states.side_effect = [
            dict(timestamp=i, states=[dict(velocity=0.0)]) for i in range(1, 6)]
        with patch.object(preflight.time, "sleep"):
            result = self.check(phase="start", native_collision="disabled")
        self.assertEqual(result["status"], "PASS_READY_FOR_INFERENCE")
        self.assertEqual(result["stationary_samples"], 5)
        self.assertEqual(self.rpc.call_count, 4)


class ReusedChannelTests(unittest.TestCase):
    def test_prepared_channel_reuses_sdk_but_gets_new_uuid_and_state_for_each_check(self):
        callbacks, calls, nodes = {}, [], []
        state = healthy()
        robot = Mock()
        robot.get_motion_control_status.side_effect = lambda: state

        class Node:
            def __init__(self, name):
                nodes.append(name)
            def create_subscriber(self, topic, kind, qos, callback):
                callbacks[topic] = callback
                return object()
            def create_publisher(self, topic, kind, qos):
                def publish(request):
                    calls.append((topic, request.uuid))
                    callback = callbacks[topic.replace("/request", "/response")]
                    callback(types.SimpleNamespace(uuid=request.uuid, result=0, config=collision()))
                return types.SimpleNamespace(publish=publish)

        sdk = types.ModuleType("agibot_gdk")
        sdk.dds = types.SimpleNamespace(Node=Node, GDKQoS=lambda: object())
        sdk.gdk_init, sdk.gdk_release, sdk.Robot = Mock(), Mock(), Mock()
        messages = types.ModuleType("mc_msgs_pb.mc_service_pb2")
        messages.GetCollisionDetectionConfigResponse = object
        messages.SetCollisionDetectionConfigRequest = types.SimpleNamespace
        modules = {
            "agibot_gdk": sdk, "mc_msgs_pb": types.ModuleType("mc_msgs_pb"),
            "mc_msgs_pb.mc_service_pb2": messages,
            "genie_msgs_pb": types.ModuleType("genie_msgs_pb"),
            "genie_msgs_pb.msg": types.ModuleType("genie_msgs_pb.msg"),
            "genie_msgs_pb.msg.CommonRequest_pb2": types.SimpleNamespace(CommonRequest=types.SimpleNamespace),
            "genie_msgs_pb.msg.CommonResponse_pb2": types.SimpleNamespace(CommonResponse=object),
        }
        with patch.dict(sys.modules, modules), patch.object(preflight.Path, "read_text", return_value=preflight.ROBOT_ID):
            channel = preflight.ControllerPreflight(robot)
        channel.created_at -= 1.0
        with patch.object(preflight.time, "sleep") as sleep:
            first = channel.check()
            second = channel.check()
        self.assertEqual(first["status"], "PASS_PREPARED_CONTROLLER")
        self.assertTrue(second["connection_reused"])
        self.assertEqual(len(nodes), 1)
        self.assertEqual(len(calls), 6)
        self.assertEqual(len({uuid for _, uuid in calls}), 6)
        self.assertEqual(robot.get_motion_control_status.call_count, 6)
        self.assertEqual(channel.replies, {})
        self.assertEqual(channel.pending, set())
        sleep.assert_not_called()
        state.error_msg = "collision detected"
        with self.assertRaisesRegex(RuntimeError, "native collision"):
            channel.check()
        channel.close()
        sdk.gdk_init.assert_not_called()
        sdk.gdk_release.assert_not_called()
        sdk.Robot.assert_not_called()

    def test_shared_gdk_reads_are_rejected_on_nonowner_thread(self):
        channel = preflight.ControllerPreflight.__new__(preflight.ControllerPreflight)
        channel.owner_thread = -1
        with self.assertRaisesRegex(RuntimeError, "GDK owner thread"):
            channel.check()


class GateTests(unittest.TestCase):
    def setUp(self):
        self.state = dict(status="PREWARMED", ready=False, controller_preflight_passed=False)
        self.lock, self.requests = threading.Lock(), queue.Queue(maxsize=1)
        self.called_on = []
        def check():
            self.called_on.append(threading.get_ident())
            return dict(status="PASS_PREPARED_CONTROLLER", controller_check_s=.02,
                        connection_reused=True, runtime_variant=gate_module.RUNTIME_VARIANT)
        self.gate = gate_module.ControllerCheckGate(self.state, self.lock, self.requests, check)
        self.command = dict(op="prepare_controller", runtime_variant=gate_module.RUNTIME_VARIANT)

    def start_request(self):
        result = {}
        def run():
            try:
                result["report"] = self.gate.request(self.command)
            except Exception as error:
                result["error"] = error
        thread = threading.Thread(target=run)
        thread.start()
        return thread, result

    def test_io_thread_enqueues_and_owner_thread_checks_before_arm(self):
        with self.assertRaisesRegex(ValueError, "successful fresh"):
            self.gate.require_for_arm()
        thread, result = self.start_request()
        job = self.requests.get(timeout=1)
        self.assertEqual(self.state["status"], "CHECKING_CONTROLLER")
        self.assertEqual(self.called_on, [])
        with self.assertRaises(ValueError):
            self.gate.request(self.command)
        self.gate.process(job)
        thread.join(timeout=1)
        self.assertFalse(thread.is_alive())
        self.assertEqual(self.called_on, [threading.get_ident()])
        self.assertEqual(result["report"]["status"], "PASS_PREPARED_CONTROLLER")
        self.gate.require_for_arm()
        with self.assertRaises(ValueError):
            self.gate.request(self.command)

    def test_failed_check_cannot_open_arm_gate(self):
        self.gate.check = Mock(side_effect=RuntimeError("fresh hardware fault"))
        thread, result = self.start_request()
        with self.assertRaisesRegex(RuntimeError, "fresh hardware fault"):
            self.gate.process(self.requests.get(timeout=1))
        thread.join(timeout=1)
        self.assertIn("fresh hardware fault", str(result["error"]))
        with self.assertRaises(ValueError):
            self.gate.require_for_arm()

    def test_timed_out_request_is_not_executed_later(self):
        self.gate.timeout_s = .01
        thread, result = self.start_request()
        job = self.requests.get(timeout=1)
        thread.join(timeout=1)
        self.assertIsInstance(result["error"], TimeoutError)
        with self.assertRaisesRegex(TimeoutError, "abandoned"):
            self.gate.process(job)
        self.assertEqual(self.called_on, [])
        with self.assertRaises(ValueError):
            self.gate.require_for_arm()

    def test_wrong_version_does_not_enqueue_or_check(self):
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            self.gate.request(dict(op="prepare_controller", runtime_variant="old"))
        self.assertTrue(self.requests.empty())
        self.assertEqual(self.called_on, [])

    def test_new_session_never_inherits_previous_success(self):
        thread, _ = self.start_request()
        self.gate.process(self.requests.get(timeout=1))
        thread.join(timeout=1)
        fresh = gate_module.ControllerCheckGate(
            dict(status="PREWARMED", ready=False, controller_preflight_passed=False),
            threading.Lock(), queue.Queue(), self.gate.check)
        with self.assertRaises(ValueError):
            fresh.require_for_arm()

    def test_real_wait_loop_runs_controller_request_before_arm_on_owner(self):
        tree = ast.parse((ROOT / "g2_groot_continuous.py").read_text())
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "wait_for_session_arm")
        namespace = dict(queue=queue)
        exec(compile(ast.Module(body=[function], type_ignores=[]), "executor-wait", "exec"), namespace)
        job = dict(op="prepare_controller")
        requests = queue.Queue()
        requests.put(job)
        requests.put(dict(op="arm_session"))
        owner = []
        gate = types.SimpleNamespace(process=lambda value: owner.append((value, threading.get_ident())))
        self.assertTrue(namespace["wait_for_session_arm"](
            True, requests, lambda: None, threading.Event(), controller_preflight=gate))
        self.assertEqual(owner, [(job, threading.get_ident())])


if __name__ == "__main__":
    unittest.main()
