"""Worker ownership regressions using mocks only; no GPU, broker or robot."""

from contextlib import ExitStack
import importlib.util
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import MagicMock, Mock, call, patch


def module(name, **attributes):
    value = types.ModuleType(name)
    value.__dict__.update(attributes)
    return value


def package(name):
    value = module(name)
    value.__path__ = []
    return value


# Import the sibling candidate, even when another worker was imported earlier.
# Stub MQTT at import time so this suite also runs on a workstation without paho.
fake_mqtt = module(
    "paho.mqtt.client", CallbackAPIVersion=types.SimpleNamespace(VERSION2=2)
)
with patch.dict(
    sys.modules,
    {
        "paho": package("paho"),
        "paho.mqtt": package("paho.mqtt"),
        "paho.mqtt.client": fake_mqtt,
    },
):
    specification = importlib.util.spec_from_file_location(
        "_worker_startup_cleanup_1030_target",
        Path(__file__).with_name("agi1_xichong_mqtt_worker.py"),
    )
    worker = importlib.util.module_from_spec(specification)
    sys.modules[specification.name] = worker
    specification.loader.exec_module(worker)


class WorkerStartupCleanup1030Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = {
            "model_path": str(self.root / "model_1030"),
            "device": "cuda:0",
            "policy_port": 5567,
            "executor_tunnel_port": 19277,
        }
        self.process = Mock(pid=432123)
        self.process.poll.return_value = None
        self.contract = Mock()
        self.policy = MagicMock()
        self.policy.__enter__.return_value = self.policy
        self.policy.ping.return_value = True
        self.policy.get_modality_config.return_value = {}
        self.policy_client = Mock(return_value=self.policy)
        self.warmup = Mock(return_value={"status": "PASS"})
        self.executor = Mock()
        self.dependencies = {
            "agibot": package("agibot"),
            "agibot.scripts": package("agibot.scripts"),
            "agibot.scripts.run_agi2_groot": module(
                "agibot.scripts.run_agi2_groot", verify_accelerator=Mock()
            ),
            "agibot.tools": package("agibot.tools"),
            "agibot.tools.g2_xichong_policy_contract_1030": module(
                "agibot.tools.g2_xichong_policy_contract_1030",
                XichongPolicyContract=Mock(return_value=self.contract),
            ),
            "agibot.tools.g2_xichong_policy_identity": module(
                "agibot.tools.g2_xichong_policy_identity",
                validate_resident_policy=Mock(),
                checkpoint_identity=Mock(return_value={"model_path": self.config["model_path"]}),
            ),
            "agibot.tools.g2_executor_client": module(
                "agibot.tools.g2_executor_client",
                PersistentExecutorClient=Mock(return_value=self.executor),
            ),
            "gr00t": package("gr00t"),
            "gr00t.policy": package("gr00t.policy"),
            "gr00t.policy.server_client": module(
                "gr00t.policy.server_client", PolicyClient=self.policy_client
            ),
            "g2_xichong_policy_warmup": module(
                "g2_xichong_policy_warmup", warm_resident_policy=self.warmup
            ),
        }
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(sys.modules, self.dependencies))
        self.stack.enter_context(patch.object(worker, "STATE_DIR", self.root))
        self.stack.enter_context(patch.object(worker, "RUNTIME_STATE", self.root / "runtime.json"))
        self.stack.enter_context(patch.object(worker, "POLICY_LOG", self.root / "policy.log"))
        self.stack.enter_context(patch.object(worker, "require_free_local_ports"))
        self.popen = self.stack.enter_context(
            patch.object(worker.subprocess, "Popen", return_value=self.process)
        )

    def started_log(self):
        return self.popen.call_args.kwargs["stdout"]

    def test_policy_pid_is_persisted_before_first_ping_and_warmup(self):
        def assert_recorded():
            record = json.loads(worker.RUNTIME_STATE.read_text())
            self.assertEqual(record["processes"], {"policy": self.process.pid})
            self.assertEqual(record["policy_identity"]["policy_port"], 5567)
            self.assertEqual(record["policy_identity"]["model_path"], self.config["model_path"])
            return True

        self.policy.ping.side_effect = assert_recorded
        self.warmup.side_effect = lambda *_args, **_kwargs: (
            assert_recorded() and {"status": "PASS"}
        )
        with patch("builtins.print"):
            process, stream = worker.start_policy(self.config)
        try:
            self.assertIs(process, self.process)
            self.assertIs(stream, self.started_log())
            self.assertFalse(stream.closed)
            self.assertTrue(self.popen.call_args.kwargs["start_new_session"])
            self.warmup.assert_called_once()
        finally:
            stream.close()

    def test_keyboard_interrupt_during_loading_stops_child_and_closes_log(self):
        self.policy.ping.side_effect = KeyboardInterrupt
        with patch.object(worker, "stop_policy_process") as stop:
            with self.assertRaises(KeyboardInterrupt):
                worker.start_policy(self.config)
        stop.assert_called_once_with(self.process)
        self.assertTrue(self.started_log().closed)
        self.warmup.assert_not_called()

    def test_record_write_failure_stops_child_before_any_policy_call(self):
        with (
            patch.object(worker, "save_runtime_state", side_effect=OSError("disk full")),
            patch.object(worker, "stop_policy_process") as stop,
        ):
            with self.assertRaisesRegex(OSError, "disk full"):
                worker.start_policy(self.config)
        stop.assert_called_once_with(self.process)
        self.assertTrue(self.started_log().closed)
        self.policy_client.assert_not_called()

    def test_popen_failure_closes_log_without_stopping_an_unowned_process(self):
        self.popen.side_effect = OSError("cannot spawn")
        with patch.object(worker, "stop_policy_process") as stop:
            with self.assertRaisesRegex(OSError, "cannot spawn"):
                worker.start_policy(self.config)
        stop.assert_called_once_with(None)
        self.assertTrue(self.started_log().closed)

    def test_cleanup_failure_still_closes_startup_log(self):
        self.policy.ping.side_effect = KeyboardInterrupt
        with patch.object(worker, "stop_policy_process", side_effect=RuntimeError("stop failed")):
            with self.assertRaisesRegex(RuntimeError, "stop failed"):
                worker.start_policy(self.config)
        self.assertTrue(self.started_log().closed)

    def test_policy_stop_escalates_to_sigterm_after_sigint_timeout(self):
        self.process.wait.side_effect = [subprocess.TimeoutExpired("policy", 10), 0]
        with patch.object(worker.os, "killpg") as killpg:
            worker.stop_policy_process(self.process)
        self.assertEqual(
            killpg.call_args_list,
            [call(self.process.pid, signal.SIGINT), call(self.process.pid, signal.SIGTERM)],
        )
        self.assertEqual(self.process.wait.call_args_list, [call(timeout=10), call(timeout=5)])

    def test_policy_stop_escalates_to_sigkill_and_waits_for_exit(self):
        self.process.wait.side_effect = [
            subprocess.TimeoutExpired("policy", 10),
            subprocess.TimeoutExpired("policy", 5),
            0,
        ]
        with patch.object(worker.os, "killpg") as killpg:
            worker.stop_policy_process(self.process)
        self.assertEqual(
            killpg.call_args_list,
            [
                call(self.process.pid, signal.SIGINT),
                call(self.process.pid, signal.SIGTERM),
                call(self.process.pid, signal.SIGKILL),
            ],
        )
        self.assertEqual(
            self.process.wait.call_args_list, [call(timeout=10), call(timeout=5), call(timeout=5)]
        )

    def test_policy_stop_reports_failure_if_sigkill_does_not_finish(self):
        self.process.wait.side_effect = subprocess.TimeoutExpired("policy", 5)
        with patch.object(worker.os, "killpg"):
            with self.assertRaisesRegex(RuntimeError, "could not be stopped"):
                worker.stop_policy_process(self.process)

    def test_policy_stop_ignores_absent_and_already_finished_children(self):
        self.process.poll.return_value = 0
        with patch.object(worker.os, "killpg") as killpg:
            worker.stop_policy_process(None)
            worker.stop_policy_process(self.process)
        killpg.assert_not_called()
        self.process.wait.assert_not_called()

    def test_main_registers_sighup_to_same_graceful_handler_as_sigterm(self):
        lock = Mock()
        client = MagicMock()
        client.connect.side_effect = KeyboardInterrupt
        with (
            patch.object(worker, "static_checks", return_value=(self.config, {})),
            patch.object(worker, "acquire_worker_lock", return_value=lock),
            patch.object(worker, "cleanup_recorded_runtime"),
            patch.object(worker, "stop_execution_slot"),
            patch.object(worker, "stop_resident_robot_bridge"),
            patch.object(worker, "stop_policy_process"),
            patch.object(worker.mqtt, "Client", return_value=client, create=True),
            patch.object(worker.signal, "signal") as register,
            patch.object(sys, "argv", ["worker"]),
            patch("builtins.print"),
        ):
            worker.main()
        handlers = {args.args[0]: args.args[1] for args in register.call_args_list}
        self.assertIn(signal.SIGHUP, handlers)
        self.assertIs(handlers[signal.SIGHUP], handlers[signal.SIGTERM])
        with self.assertRaises(KeyboardInterrupt):
            handlers[signal.SIGHUP](signal.SIGHUP, None)
        self.executor.close.assert_called_once()
        lock.close.assert_called_once()
        self.popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
