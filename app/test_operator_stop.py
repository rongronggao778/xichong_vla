"""Exercise Ctrl+C orchestration with fake child/SSH, without contacting a robot."""
import io
import signal
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import run_agi1_inference
from agibot.robot import run_agi2_inference as supervised


class Pipe(io.StringIO):
    def close(self):
        self.saved = self.getvalue()
        super().close()


class Guard:
    def __init__(self):
        self.stdin = Pipe()
        self.stdout = io.StringIO('GUARD_READY\nGUARD_ARMED\nSTOP_RESULT={"stopped_feedback_verified": true}\n')
    def poll(self):
        return None
    def wait(self, timeout=None):
        return 0


class Child:
    pid = 123456
    def __init__(self):
        self.interrupted = False
    def poll(self):
        if not self.interrupted:
            self.interrupted = True
            signal.raise_signal(signal.SIGINT)
        return None
    def wait(self, timeout=None):
        return 130


class StopTests(TestCase):
    def test_summary_collision_classification_ignores_generic_status_prefix(self):
        self.assertFalse(
            supervised.summary_reports_collision(
                {"robot_error": "native collision/mode/error latched: 0/1/0: ; pairs=[],[]"}
            )
        )
        self.assertTrue(
            supervised.summary_reports_collision(
                {"robot_error": "native collision/mode/error latched: 0/1/0: Collision detected; pairs=[],[]"}
            )
        )

    def test_ctrl_c_stops_producer_and_requests_independent_safe_stop(self):
        old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
        guard, child = Guard(), Child()
        try:
            with tempfile.TemporaryDirectory() as directory, patch.object(supervised, 'HERE', Path(directory)), patch.object(supervised.subprocess, 'Popen', side_effect=[guard, child]) as popen, patch.object(supervised.os, 'killpg') as kill, patch('sys.stdout', new_callable=io.StringIO) as output:
                result = supervised.main(['--single-step'])
                self.assertEqual(result, 130)
                self.assertEqual(guard.stdin.saved, 'ARM\nSTOP\n')
                self.assertEqual([c.args[1] for c in kill.call_args_list], [signal.SIGSTOP, signal.SIGINT, signal.SIGCONT])
                command = popen.call_args_list[1].args[0]
                self.assertEqual(command[command.index('--mode')+1], 'single')
                self.assertIn('机器人反馈已确认停止', output.getvalue())
        finally:
            for s, handler in old.items():
                signal.signal(s, handler)

    def test_already_stopped_reply_requires_stable_feedback(self):
        import json
        import types
        from unittest.mock import MagicMock
        for reason, expected in [('软急停已执行，无须重复执行', True), ('other failure', False)]:
            stopper = MagicMock()
            stopper.safe_stop.return_value = dict(verified=False, result=1, reason=reason)
            robot = MagicMock()
            robot.get_motion_control_status.return_value = types.SimpleNamespace(mode=0)
            counter = iter(range(1, 10000))
            robot.get_joint_states.side_effect = lambda: dict(timestamp=next(counter), states=[dict(velocity=0.0)])
            clock = MagicMock()
            clock.now_ns.return_value = 1000000
            modules = {
                'agibot_gdk': types.SimpleNamespace(Robot=lambda: robot),
                'g2_groot_breakpoint_micro_test': types.SimpleNamespace(SafeStopChannel=lambda: stopper),
                'g2_ptp_clock': types.SimpleNamespace(PTPClock=lambda: clock),
            }
            with patch.dict('sys.modules', modules), patch('pathlib.Path.read_text', return_value='G2A0104C300331'), patch('sys.stdin', io.StringIO('ARM\nSTOP\n')), patch('sys.stdout', new_callable=io.StringIO) as output:
                exec(compile(supervised.REMOTE_GUARD, 'guard', 'exec'), {})
                line = next(x for x in output.getvalue().splitlines() if x.startswith('STOP_RESULT='))
                self.assertEqual(json.loads(line.split('=',1)[1])['stopped_feedback_verified'], expected)
