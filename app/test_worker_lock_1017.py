"""Real process flock regressions; no GPU, MQTT, robot or production lock."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import agi1_xichong_mqtt_worker as worker


HOLDER = '''
import fcntl,json,sys
from pathlib import Path
lock=Path(sys.argv[1]).open('a+')
fcntl.flock(lock,fcntl.LOCK_EX)
lock.seek(0);lock.truncate();lock.write('owner sentinel\\n');lock.flush()
print('LOCKED',flush=True)
sys.stdin.readline()
'''


class WorkerLock1017Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.path = self.root/'worker.lock'

    def tearDown(self):
        self.temp.cleanup()

    def holder(self):
        process = subprocess.Popen([sys.executable,'-u','-c',HOLDER,str(self.path)],
                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        self.assertEqual(process.stdout.readline().strip(),'LOCKED')
        self.addCleanup(lambda: process.poll() is None and process.kill())
        self.addCleanup(process.stdout.close)
        return process

    def test_competing_process_does_not_truncate_or_replace_lock(self):
        process = self.holder()
        inode = self.path.stat().st_ino
        self.assertIsNone(worker.acquire_worker_lock(self.path))
        self.assertEqual(self.path.read_text(),'owner sentinel\n')
        self.assertEqual(self.path.stat().st_ino,inode)
        self.assertIsNone(process.poll())
        process.stdin.write('quit\n');process.stdin.flush();process.stdin.close()
        process.wait(timeout=3)

    def test_exit_releases_lock_without_removing_file(self):
        process = self.holder();inode = self.path.stat().st_ino
        process.kill();process.wait(timeout=3);process.stdin.close()
        lock=worker.acquire_worker_lock(self.path)
        self.assertIsNotNone(lock)
        try:
            self.assertEqual(json.loads(self.path.read_text())['worker_pid'],os.getpid())
            self.assertEqual(self.path.stat().st_ino,inode)
        finally:lock.close()

    def test_stale_record_does_not_block_acquisition(self):
        self.path.write_text('{"worker_pid":99999999}\n')
        lock=worker.acquire_worker_lock(self.path)
        try:self.assertEqual(json.loads(self.path.read_text())['worker_pid'],os.getpid())
        finally:lock.close()

    def test_duplicate_main_returns_before_cleanup_mqtt_or_policy(self):
        process=self.holder()
        with (patch.object(worker,'static_checks',return_value=({'model_path':'/unused'},{})),
              patch('agibot.tools.g2_xichong_policy_identity.checkpoint_identity',return_value={}),
              patch.object(worker,'STATE_DIR',self.root),
              patch.object(worker,'WORKER_LOCK',self.path),
              patch.object(worker,'RUNTIME_STATE',self.root/'runtime.json'),
              patch.object(worker,'cleanup_recorded_runtime') as cleanup,
              patch.object(worker,'start_policy') as policy,
              patch.object(worker.mqtt,'Client') as mqtt,
              patch.object(sys,'argv',['worker']),patch('builtins.print') as output):
            self.assertIsNone(worker.main())
        cleanup.assert_not_called();policy.assert_not_called();mqtt.assert_not_called()
        self.assertIn('本次未重复启动',output.call_args.args[0])
        self.assertIsNone(process.poll())
        process.stdin.write('quit\n');process.stdin.flush();process.stdin.close();process.wait(timeout=3)

    def test_empty_legacy_lock_uses_record_only_for_diagnostic(self):
        self.path.write_text('')
        state=self.root/'state.json';state.write_text('{"worker_pid":1234}')
        with patch('builtins.print') as output:worker.report_existing_worker(self.path,state)
        self.assertIn('PID=1234',output.call_args.args[0])
        self.assertNotIn('READY 已',output.call_args.args[0])

    def test_metadata_failure_releases_acquired_lock(self):
        with patch.object(worker.json,'dump',side_effect=OSError('disk full')):
            with self.assertRaisesRegex(OSError,'disk full'):worker.acquire_worker_lock(self.path)
        lock=worker.acquire_worker_lock(self.path)
        self.assertIsNotNone(lock);lock.close()


if __name__=='__main__':unittest.main()
