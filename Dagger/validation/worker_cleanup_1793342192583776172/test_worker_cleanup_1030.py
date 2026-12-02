"""CPU-only ownership and shutdown tests; never contact GPU, MQTT or robot."""

import fcntl
import json
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import cleanup_agi1_xichong_services as cleanup

ROOT = Path("/isolated/model_1030")
CONFIG = {"model_path": "/checkpoints/model_1030", "policy_port": 5567}
POLICY = str(ROOT / "runtime/agibot/scripts/run_agi1_policy_server.py")
ARGV = (
    "/env/bin/python",
    "-u",
    POLICY,
    "--model-path",
    CONFIG["model_path"],
    "--port",
    "5567",
)
PROCESS = cleanup.Process(1234, 1, 555, ARGV)


class CleanupTests(unittest.TestCase):
    def test_exact_policy_identity(self):
        self.assertTrue(cleanup.is_orphan_policy(PROCESS, ROOT, CONFIG))
        for argument, replacement in (
            (POLICY, "/other/runtime/agibot/scripts/run_agi1_policy_server.py"),
            (CONFIG["model_path"], "/checkpoints/old_model"),
            ("5567", "5568"),
            ("/env/bin/python", "/bin/echo"),
        ):
            argv = tuple(replacement if value == argument else value for value in ARGV)
            self.assertFalse(
                cleanup.is_orphan_policy(
                    cleanup.Process(1234, 1, 555, argv), ROOT, CONFIG
                )
            )
        self.assertFalse(
            cleanup.is_orphan_policy(
                cleanup.Process(1234, 999, 555, ARGV), ROOT, CONFIG
            )
        )
        self.assertFalse(
            cleanup.is_orphan_policy(
                cleanup.Process(1234, 1, 555, ARGV + ("--port", "5567")), ROOT, CONFIG
            )
        )

    def test_python_inline_code_is_not_a_script(self):
        self.assertIsNone(cleanup.python_script(("python3", "-c", POLICY)))
        self.assertIsNone(cleanup.python_script(("python3", "-m", POLICY)))

    def test_worker_identity_uses_exact_script_argument(self):
        script = str(ROOT / "agi1_xichong_mqtt_worker.py")
        self.assertTrue(
            cleanup.is_worker(cleanup.Process(1, 0, 1, ("python3", script)), ROOT)
        )
        self.assertFalse(
            cleanup.is_worker(cleanup.Process(1, 0, 1, ("python3", "-c", script)), ROOT)
        )
        self.assertFalse(
            cleanup.is_worker(
                cleanup.Process(1, 0, 1, ("python3", script + ".old")), ROOT
            )
        )

    def test_proc_stat_handles_parentheses_and_spaces(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name) / "1234"
            directory.mkdir()
            fields = ["S", "1"] + ["0"] * 17 + ["555"] + ["0"] * 5
            (directory / "stat").write_text(
                "1234 (odd ) process name) " + " ".join(fields)
            )
            (directory / "cmdline").write_bytes(
                b"\0".join(value.encode() for value in ARGV) + b"\0"
            )
            self.assertEqual(cleanup.read_process(1234, Path(name)), PROCESS)

    def test_pid_reuse_never_signals_replacement(self):
        replacement = cleanup.Process(1234, 1, 556, ARGV)
        with (
            patch.object(cleanup, "read_process", return_value=replacement),
            patch.object(cleanup.os, "kill") as kill,
        ):
            self.assertFalse(
                cleanup.send_checked_signal(
                    PROCESS, lambda process: True, signal.SIGKILL
                )
            )
        kill.assert_not_called()

    def test_parent_or_arguments_changed_refuses_signal(self):
        changed = cleanup.Process(1234, 999, 555, ARGV)
        with (
            patch.object(cleanup, "read_process", return_value=changed),
            patch.object(cleanup.os, "kill") as kill,
        ):
            with self.assertRaisesRegex(RuntimeError, "身份或父进程已改变"):
                cleanup.send_checked_signal(
                    PROCESS,
                    lambda process: cleanup.is_orphan_policy(process, ROOT, CONFIG),
                    signal.SIGKILL,
                )
        kill.assert_not_called()

    def test_pidfd_revalidates_identity_after_open(self):
        replacement = cleanup.Process(1234, 1, 556, ARGV)
        with (
            patch.object(cleanup, "read_process", side_effect=[PROCESS, replacement]),
            patch.object(cleanup.os, "pidfd_open", return_value=77, create=True),
            patch.object(cleanup.signal, "pidfd_send_signal", create=True) as send,
            patch.object(cleanup.os, "close") as close,
        ):
            self.assertFalse(
                cleanup.send_checked_signal(
                    PROCESS, lambda process: True, signal.SIGKILL
                )
            )
        send.assert_not_called()
        close.assert_called_once_with(77)

    def test_policy_escalates_only_if_it_stays_alive(self):
        steps = ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 5))
        with (
            patch.object(cleanup, "send_checked_signal", return_value=True) as send,
            patch.object(cleanup, "wait_exit", side_effect=[False, False, True]),
        ):
            cleanup.stop_process(PROCESS, lambda process: True, steps)
        self.assertEqual(
            [call.args[2] for call in send.call_args_list],
            [signal.SIGINT, signal.SIGTERM, signal.SIGKILL],
        )

    def test_normal_policy_exit_does_not_escalate(self):
        with (
            patch.object(cleanup, "send_checked_signal", return_value=True) as send,
            patch.object(cleanup, "wait_exit", return_value=True),
        ):
            cleanup.stop_process(
                PROCESS,
                lambda process: True,
                ((signal.SIGINT, 10), (signal.SIGKILL, 5)),
            )
        self.assertEqual(send.call_count, 1)

    def test_worker_is_never_force_killed(self):
        with (
            patch.object(cleanup, "send_checked_signal", return_value=True) as send,
            patch.object(cleanup, "wait_exit", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "未启动新 Worker"):
                cleanup.stop_process(
                    PROCESS, lambda process: True, ((signal.SIGTERM, 120),)
                )
        self.assertEqual(
            [call.args[2] for call in send.call_args_list], [signal.SIGTERM]
        )

    def test_lock_inode_and_contents_preserved(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            path = root / "mqtt_tasks/worker.lock"
            path.parent.mkdir()
            path.write_text('{"worker_pid": 1234}\n')
            inode = path.stat().st_ino
            with cleanup.worker_lock(root):
                with self.assertRaisesRegex(RuntimeError, "持有 worker.lock"):
                    with cleanup.worker_lock(root):
                        self.fail("second lock unexpectedly acquired")
            self.assertEqual(path.stat().st_ino, inode)
            self.assertEqual(path.read_text(), '{"worker_pid": 1234}\n')
            with path.open() as stream:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def test_cleanup_orders_worker_lock_orphans_record_and_port(self):
        events = []
        worker_process = cleanup.Process(
            2345, 2000, 666, ("python3", str(ROOT / "agi1_xichong_mqtt_worker.py"))
        )

        @contextmanager
        def lock(root):
            events.append("lock")
            yield
            events.append("unlock")

        worker = Mock()
        worker.cleanup_recorded_runtime.side_effect = lambda config: events.append(
            "record"
        )
        worker.require_free_local_ports.side_effect = lambda ports, owner: (
            events.append(("ports", ports))
        )
        with (
            patch.object(cleanup.Path, "read_text", return_value=json.dumps(CONFIG)),
            patch.object(
                cleanup, "processes", side_effect=[[worker_process], [PROCESS]]
            ),
            patch.object(cleanup, "worker_lock", side_effect=lock),
            patch.object(
                cleanup,
                "stop_process",
                side_effect=lambda process, matches, steps: events.append(
                    ("stop", process.pid)
                ),
            ),
        ):
            cleanup.cleanup(ROOT, worker)
        self.assertEqual(
            events,
            [
                ("stop", 2345),
                "lock",
                ("stop", 1234),
                "record",
                ("ports", (5567,)),
                "unlock",
            ],
        )

    def test_record_cleanup_failure_is_propagated_and_prevents_port_success(self):
        worker = Mock()
        worker.cleanup_recorded_runtime.side_effect = RuntimeError(
            "record identity mismatch"
        )
        with (
            patch.object(cleanup.Path, "read_text", return_value=json.dumps(CONFIG)),
            patch.object(cleanup, "processes", return_value=[]) as processes,
            patch.object(cleanup, "worker_lock"),
            patch.object(cleanup, "stop_process") as stop,
        ):
            with self.assertRaisesRegex(RuntimeError, "record identity mismatch"):
                cleanup.cleanup(ROOT, worker)
        self.assertEqual(processes.call_count, 2)
        stop.assert_not_called()
        worker.require_free_local_ports.assert_not_called()

    @unittest.skipUnless(Path("/proc/self/stat").exists(), "Linux /proc required")
    def test_signal_escalation_with_isolated_dummy_child(self):
        # This subprocess owns no GPU, network connection or robot interface.
        script = (
            "import signal,time;"
            "signal.signal(signal.SIGINT,signal.SIG_IGN);"
            "signal.signal(signal.SIGTERM,signal.SIG_IGN);"
            "print('ready',flush=True);time.sleep(60)"
        )
        process = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            self.assertEqual(process.stdout.readline().strip(), "ready")
            expected = cleanup.read_process(process.pid)
            self.assertIsNotNone(expected)
            cleanup.stop_process(
                expected,
                lambda current: (
                    current.argv == expected.argv and current.ppid == expected.ppid
                ),
                ((signal.SIGINT, 0.1), (signal.SIGTERM, 0.1), (signal.SIGKILL, 2)),
            )
            self.assertEqual(process.wait(timeout=2), -signal.SIGKILL)
        finally:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=2)
            process.stdout.close()


if __name__ == "__main__":
    unittest.main()
