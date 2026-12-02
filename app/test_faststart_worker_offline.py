"""Test deployment wiring and Worker ownership with fake clients/processes only.

Reads checked-in configuration and backup hashes; writes only temporary files.
Never opens a GPU, MQTT connection, SSH connection, or production lock.
"""
import ast
import fcntl
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import types
import unittest
from unittest.mock import MagicMock, Mock, patch

import agi1_xichong_mqtt_worker as worker
import faststart_runtime as runtime
import g2_xichong_policy_warmup as warmup
from agibot.scripts import run_agi2_groot as launcher
from agibot.tools import g2_executor_client


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CONFIG = json.loads((HERE / 'config.json').read_text())


def literal_constants(path):
    values = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return values


class ActualDeploymentTests(unittest.TestCase):
    def test_actual_model_config_agrees_with_warmup_and_controller_identity(self):
        identity = json.loads((ROOT / 'controller_faststart/runtime/xichong_model_1030_faststart.json').read_text())
        self.assertEqual(CONFIG['model_path'], warmup.EXPECTED_MODEL_PATH)
        self.assertEqual(CONFIG['model_path'], identity['model_path'])
        self.assertTrue((Path(CONFIG['model_path']) / 'model.safetensors.index.json').is_file())

    def test_actual_worker_controller_topics_and_variant_match(self):
        controller = literal_constants(ROOT / 'controller_faststart/runtime/xichong_inference_faststart_base.py')
        for name in ('REQUEST', 'STATUS', 'AVAILABILITY'):
            actual = getattr(worker, name + '_TOPIC')
            self.assertEqual(actual, controller['MQTT_' + name + '_TOPIC'])
            self.assertEqual(actual, '/wxf/agi1/xichong-faststart/' + name.lower())
        self.assertEqual(worker.RUNTIME_VARIANT, controller['RUNTIME_VARIANT'])
        self.assertEqual(worker.RUNTIME_VARIANT, CONFIG['runtime_variant'])
        guard = (ROOT / 'controller_faststart/runtime/xichong_inference_1030_faststart.py').read_text()
        self.assertIn('payload.get("runtime_variant") != RUNTIME_VARIANT', guard)

    def test_original_profiles_and_pose_files_match_immutable_backup_hashes(self):
        manifests = sorted((ROOT / 'backups').glob('inference_before_*/original_manifest.json'))
        self.assertEqual(len(manifests), 1)
        original = json.loads(manifests[0].read_text())
        names = [name for name in original if name.endswith('.json') and (
            name.startswith('profile') or name.startswith('reference_poses/'))]
        self.assertIn('profile_h4x2.json', names)
        self.assertIn('reference_poses/xichong_agi1_initial_pose.json', names)
        for name in names:
            with self.subTest(path=name):
                self.assertEqual(hashlib.sha256((HERE / name).read_bytes()).hexdigest(),
                                 original[name]['sha256'])

    def test_release_bundle_contains_all_faststart_sources_and_current_profile(self):
        sources = dict(launcher.ROBOT_FILES, **{'continuous_profile.json': worker.PROFILE})
        self.assertTrue(all(path.is_file() for path in sources.values()))
        self.assertTrue(Path(CONFIG['pi05_solver']).is_file())
        with patch.dict(launcher.ROBOT_FILES, {'continuous_profile.json': worker.PROFILE}):
            bundle, manifest, release = launcher.make_bundle(CONFIG)
        self.assertEqual(len(release), 16)
        with tarfile.open(fileobj=io.BytesIO(bundle), mode='r:gz') as archive:
            names = set(archive.getnames())
            self.assertEqual(names, set(manifest['files']) | {'manifest.json'})
            self.assertTrue({'g2_faststart_planner_service.py', 'g2_faststart_planner_client.py',
                             'g2_faststart_preflight_gate.py'}.issubset(names))
            for name, digest in manifest['files'].items():
                self.assertEqual(hashlib.sha256(archive.extractfile(name).read()).hexdigest(), digest)
            self.assertEqual(archive.extractfile('continuous_profile.json').read(), worker.PROFILE.read_bytes())

    def test_test_worker_is_blocked_by_an_existing_shared_lock_owner(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path = root / 'shared-worker.lock'
            with path.open('a+') as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.write('old worker sentinel\n'); held.flush()
                with (patch.object(worker, 'WORKER_LOCK', path),
                      patch.object(worker, 'STATE_DIR', root),
                      patch.object(worker, 'RUNTIME_STATE', root / 'test-runtime.json'),
                      patch.object(worker, 'static_checks', return_value=(CONFIG, {})),
                      patch('agibot.tools.g2_xichong_policy_identity.checkpoint_identity', return_value={}),
                      patch.object(worker, 'cleanup_recorded_runtime') as cleanup,
                      patch.object(worker, 'start_policy') as policy,
                      patch.object(worker.mqtt, 'Client') as mqtt,
                      patch.object(worker.subprocess, 'Popen') as process,
                      patch.object(sys, 'argv', ['test-worker']), patch('builtins.print')):
                    self.assertIsNone(worker.main())
                cleanup.assert_not_called(); policy.assert_not_called()
                mqtt.assert_not_called(); process.assert_not_called()
                self.assertEqual(path.read_text(), 'old worker sentinel\n')


class StartCheckTransportTests(unittest.TestCase):
    def test_fresh_check_reuses_executor_rpc_without_old_ssh_prepare(self):
        client = MagicMock()
        client.__enter__.return_value = client
        answer = dict(status='PASS_PREPARED_CONTROLLER', runtime_variant=worker.RUNTIME_VARIANT,
                      connection_reused=True, checks={'fresh': True})
        client.request.return_value = answer
        with (patch.object(g2_executor_client, 'PersistentExecutorClient', return_value=client) as factory,
              patch('run_agi1_mqtt_task.prepare_robot_controller') as legacy,
              patch.object(launcher, 'remote') as ssh):
            self.assertIs(runtime.prepare_prewarmed_controller(CONFIG), answer)
        factory.assert_called_once_with(CONFIG['executor_tunnel_port'], timeout_s=20)
        client.request.assert_called_once_with(dict(op='prepare_controller', runtime_variant=worker.RUNTIME_VARIANT))
        client.__exit__.assert_called_once()
        legacy.assert_not_called(); ssh.assert_not_called()

    def test_lost_start_reply_is_not_retried_or_sent_to_old_ssh_check(self):
        client = MagicMock()
        client.__enter__.return_value = client
        client.request.side_effect = TimeoutError('reply lost')
        with (patch.object(g2_executor_client, 'PersistentExecutorClient', return_value=client),
              patch('run_agi1_mqtt_task.prepare_robot_controller') as legacy,
              patch.object(launcher, 'remote') as ssh):
            with self.assertRaisesRegex(TimeoutError, 'reply lost'):
                runtime.prepare_prewarmed_controller(CONFIG)
        self.assertEqual(client.request.call_count, 1)
        client.__exit__.assert_called_once()
        legacy.assert_not_called(); ssh.assert_not_called()

    def test_invalid_start_proof_is_rejected_without_retry(self):
        valid = dict(status='PASS_PREPARED_CONTROLLER', runtime_variant=worker.RUNTIME_VARIANT,
                     connection_reused=True)
        for change in (dict(status='READY'), dict(runtime_variant='old'), dict(connection_reused=False)):
            with self.subTest(change=change):
                client = MagicMock(); client.__enter__.return_value = client
                client.request.return_value = dict(valid, **change)
                with patch.object(g2_executor_client, 'PersistentExecutorClient', return_value=client):
                    with self.assertRaisesRegex(RuntimeError, 'controller check failed'):
                        runtime.prepare_prewarmed_controller(CONFIG)
                self.assertEqual(client.request.call_count, 1)


class PlannerOwnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.release = self.root / 'deployment/releases/test_release'
        self.config = dict(CONFIG, robot_deploy_root=str(self.root / 'deployment'))
        self.log_path = self.root / 'planner.log'

    def process(self, output, *, returncode=None):
        process = Mock(pid=41234)
        process.stdout = io.StringIO(output)
        process.stdin = Mock()
        process.poll.return_value = returncode
        process.wait.return_value = 0
        return process

    def ready_line(self, **changes):
        value = dict(source=str(self.release), pid=5678, instance_id='test-instance')
        value.update(changes)
        return 'FASTSTART_PLANNER_READY=' + json.dumps(value) + '\n'

    def start(self, process):
        with (patch.object(runtime.subprocess, 'Popen', return_value=process) as popen,
              patch.object(launcher, 'ssh_base', return_value=['ssh', '-T'])):
            owner = runtime.start_planner_service(self.config, self.release, self.log_path)
        return owner, popen

    def test_startup_records_only_its_exact_planner_identity(self):
        process = self.process(self.ready_line())
        owner, popen = self.start(process)
        self.assertEqual(owner.identity['pid'], 5678)
        self.assertEqual(owner.identity['ssh_pid'], process.pid)
        self.assertEqual(owner.identity['script'], str(self.release / 'g2_faststart_planner_service.py'))
        command = popen.call_args.args[0]
        self.assertIn(self.config['robot_ssh'], command)
        self.assertIn('--owner-stdin', command[-1])
        self.assertIn(str(self.release), command[-1])
        self.assertNotIn('robot_runtime.py', command[-1])
        runtime.stop_planner_service(owner)
        process.stdin.write.assert_called_once_with('STOP\n')
        process.stdin.close.assert_called_once()
        process.wait.assert_called_once_with(timeout=15)
        self.assertTrue(owner.log_stream.closed)

    def test_missing_or_mismatched_ready_stops_the_owned_process(self):
        cases = [('initializing\n', RuntimeError),
                 (self.ready_line(source='/other/release'), RuntimeError),
                 (self.ready_line(pid='5678'), RuntimeError),
                 ('FASTSTART_PLANNER_READY=bad-json\n', ValueError)]
        for output, error in cases:
            with self.subTest(output=output):
                process = self.process(output)
                with (patch.object(runtime.subprocess, 'Popen', return_value=process),
                      patch.object(launcher, 'ssh_base', return_value=['ssh', '-T'])):
                    with self.assertRaises(error):
                        runtime.start_planner_service(self.config, self.release, self.log_path)
                process.stdin.write.assert_called_once_with('STOP\n')
                process.wait.assert_called_once_with(timeout=15)

    def test_exit_immediately_after_ready_is_not_advertised_as_usable(self):
        process = self.process(self.ready_line(), returncode=1)
        with (patch.object(runtime.subprocess, 'Popen', return_value=process),
              patch.object(launcher, 'ssh_base', return_value=['ssh', '-T'])):
            with self.assertRaisesRegex(RuntimeError, 'exited immediately'):
                runtime.start_planner_service(self.config, self.release, self.log_path)
        process.stdin.write.assert_not_called()

    def test_shutdown_timeout_terminates_only_the_owned_ssh(self):
        process = self.process('')
        process.wait.side_effect = [subprocess.TimeoutExpired('owned-ssh', 15), 0]
        reader = Mock(); reader.is_alive.return_value = False
        stream = Mock()
        owner = runtime.PlannerOwner(process, stream, reader, {})
        runtime.stop_planner_service(owner)
        process.stdin.write.assert_called_once_with('STOP\n')
        process.terminate.assert_called_once_with()
        self.assertEqual([call.kwargs['timeout'] for call in process.wait.call_args_list], [15, 5])
        reader.join.assert_called_once_with(timeout=2)
        stream.close.assert_called_once_with()

    def test_owner_heartbeat_is_stopped_before_final_stop_and_pipe_close(self):
        import threading
        written = []
        received = threading.Event()
        process = self.process('')
        def write(value):
            written.append(value)
            if value == 'HEARTBEAT\n':
                received.set()
        process.stdin.write.side_effect = write
        reader = Mock(); reader.is_alive.return_value = False
        owner = runtime.PlannerOwner(process, Mock(), reader, {})
        runtime.start_owner_heartbeat(owner, interval_s=0.01)
        try:
            self.assertTrue(received.wait(1))
        finally:
            runtime.stop_planner_service(owner)
        self.assertFalse(owner.heartbeat_thread.is_alive())
        self.assertTrue(owner.heartbeat_stop.is_set())
        self.assertEqual(written[-1], 'STOP\n')
        self.assertIn('HEARTBEAT\n', written[:-1])
        process.stdin.close.assert_called_once()

    def test_startup_failure_includes_remote_cause_in_exception(self):
        process = self.process('BlockingIOError: another pure planner holds the lock\n')
        with (patch.object(runtime.subprocess, 'Popen', return_value=process),
              patch.object(launcher, 'ssh_base', return_value=['ssh', '-T'])):
            with self.assertRaisesRegex(RuntimeError, 'another pure planner holds the lock'):
                runtime.start_planner_service(self.config, self.release, self.log_path)


if __name__ == '__main__':
    unittest.main(verbosity=2)
