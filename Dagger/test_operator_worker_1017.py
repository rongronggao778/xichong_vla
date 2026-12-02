"""Model-1017 completion/forwarding integration tests, no MQTT or hardware access."""
import ast
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import agi1_xichong_mqtt_worker as worker
from agibot.scripts import run_agi2_groot as launcher
from agibot.tools.g2_executor_client import PersistentExecutorClient
import test_operator_placement_gate_1017 as gate_tests

IDENTITY = gate_tests.IDENTITY


class OperatorWorker1017Tests(unittest.TestCase):
    def envelope(self):
        proof = gate_tests.OperatorPlacementTests().completed().completion_proof()
        return dict(status="PASS_COUPLED_WORKFLOW_MODEL_STATIONARY", task_completed=True,
                    acknowledgement="endpoint_verified_watchdog_clear_gdk_released",
                    task_id="task-new", checkpoint_identity=IDENTITY,
                    placement_verification=proof)

    def read(self, value, **extra):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "completed"
            path.write_text(json.dumps(value))
            return worker.read_fast_completion(path, task_id="task-new", model_identity=IDENTITY, **extra)

    def test_exit_zero_is_not_done_without_verified_placement(self):
        for code in (0, 2, -2):
            self.assertEqual(worker.terminal_task_status(code, None), "FAILED")
        self.assertEqual(worker.terminal_task_status(0, self.envelope()), "DONE")

    def test_worker_requires_both_acknowledged_nonce_ids_and_same_epoch(self):
        value = self.envelope(); proof = value['placement_verification']
        ids = {stage: proof[stage + '_confirmation']['confirmation_id'] for stage in ('release', 'placement')}
        self.assertEqual(self.read(value, executor_epoch=proof['executor_epoch'], confirmed_ids=ids), value)
        for invalid in ({}, {'release': ids['release']}, dict(ids, placement='f'*32)):
            with self.subTest(invalid=invalid), self.assertRaises(RuntimeError):
                self.read(value, confirmed_ids=invalid)
        with self.assertRaises(RuntimeError):
            self.read(value, executor_epoch='f'*32)

    def test_legacy_mechanical_pass_is_rejected_in_actual_task(self):
        value = self.envelope(); value.pop('placement_verification')
        with self.assertRaises(ValueError): self.read(value)
        for key, replacement in (('task_id', 'old'), ('checkpoint_identity', dict(IDENTITY, model_path='/old'))):
            value = self.envelope(); value[key] = replacement
            with self.subTest(key=key), self.assertRaises(RuntimeError): self.read(value)

    def test_pending_decision_is_bound_to_current_request(self):
        pending = self.envelope()['placement_verification']['release_confirmation']
        decision = {key: pending[key] for key in ('task_id','stage','confirmation_id')}
        decision['decision'] = 'confirm'
        sent = worker.operator_decision_request(pending, decision, 'task-new', IDENTITY)
        self.assertEqual(sent['op'], 'operator_confirm')
        self.assertEqual(sent['executor_epoch'], pending['executor_epoch'])
        for key, value in (('task_id','old'),('stage','placement'),('confirmation_id','f'*32),('decision','yes')):
            invalid = dict(decision, **{key:value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                worker.operator_decision_request(pending, invalid, 'task-new', IDENTITY)

    def test_human_rpc_is_single_attempt_even_if_receipt_lost(self):
        peer = MagicMock()
        peer.makefile.return_value.readline.return_value = b''
        with patch.object(worker.socket, 'create_connection', return_value=peer) as connect:
            with PersistentExecutorClient(19277) as channel, self.assertRaises(ConnectionError):
                channel.request({'op':'operator_confirm'})
        connect.assert_called_once(); peer.sendall.assert_called_once()

    def test_fast_completion_writer_validates_real_task_operator_proof(self):
        envelope = self.envelope()
        env = {'AGI1_TASK_ID':'task-new','AGI1_CHECKPOINT_IDENTITY_JSON':json.dumps(IDENTITY)}
        with tempfile.TemporaryDirectory() as directory, patch.dict(launcher.os.environ, env):
            path = Path(directory)/'completed'
            legacy = dict(envelope); legacy.pop('placement_verification')
            with self.assertRaises(ValueError): launcher.publish_fast_completion(path, legacy)
            self.assertFalse(path.exists())
            self.assertTrue(launcher.publish_fast_completion(path, envelope))
            self.assertEqual(self.read(json.loads(path.read_text()))['placement_verification'], envelope['placement_verification'])

    def test_profile_must_enable_bounded_gate_and_reobservation(self):
        config, profile = worker.static_checks()
        for key, value in (('operator_placement_confirmation',False), ('operator_confirmation_timeout_s',0),
                           ('reobserve_each_release_action',False), ('reobserve_before_predicted_release',False)):
            invalid = dict(profile, **{key:value})
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory)/'profile.json'; path.write_text(json.dumps(invalid))
                with patch.object(worker,'PROFILE',path), self.assertRaisesRegex(RuntimeError,'operator placement'):
                    worker.static_checks()

    def test_prepare_passes_task_identity_before_start_and_uses_no_motion_prewarm(self):
        tree = ast.parse(Path(worker.__file__).read_text())
        calls = [n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='start_execution_slot']
        self.assertEqual(len(calls),1)
        self.assertEqual({k.arg for k in calls[0].keywords},{'task_id','model_identity'})
        source = Path(worker.__file__).read_text()
        self.assertLess(source.index('execution_slot = start_execution_slot('), source.index('while not start_requested.is_set()'))
        self.assertLess(source.index('prepare_robot_controller(config, resident_release)'), source.index('execution_slot.activation_path.write_text'))
        self.assertIn('env["AGI1_TASK_ID"] = task_id', source)
        self.assertIn('g2_operator_placement_gate.py', launcher.ROBOT_FILES)

    def test_start_warms_model_and_prewires_identity_before_activation(self):
        source = Path(worker.__file__).read_text()
        start = source.index('_prepare_report = prepare_robot_controller')
        warm = source.index('task_warmup = warm_resident_policy(config)', start)
        channel = source.index('prestart_executor_info = executor_control.request', warm)
        activation = source.index('execution_slot.activation_path.write_text', channel)
        self.assertLess(start, warm); self.assertLess(warm, channel); self.assertLess(channel, activation)
        self.assertIn('prestart_executor_info.get("task_id") != task_id', source[channel:activation])
        self.assertIn('prestart_executor_info.get("checkpoint_identity") != loaded_identity', source[channel:activation])
        self.assertIn('reply = executor_control.request(confirmation_request)', source[activation:])

if __name__ == '__main__': unittest.main()
