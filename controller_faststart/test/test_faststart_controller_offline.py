"""Controller topic/identity tests using an in-memory MQTT client only."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'runtime'))

fake_mqtt = types.ModuleType('paho.mqtt.client')
fake_mqtt.Client = Mock
fake_package = types.ModuleType('paho')
fake_subpackage = types.ModuleType('paho.mqtt')
fake_package.mqtt = fake_subpackage
fake_subpackage.client = fake_mqtt
with patch.dict(sys.modules, {'paho': fake_package, 'paho.mqtt': fake_subpackage,
                             'paho.mqtt.client': fake_mqtt}):
    import xichong_inference_faststart_base as base
    import xichong_inference_1030_faststart as guard
    source = ROOT.parent / 'controller_source_20261104/runtime/xichong_inference.py'
    spec = importlib.util.spec_from_file_location('production_session_for_test', source)
    production = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(production)


class FaststartControllerTests(unittest.TestCase):
    def make(self):
        identity = json.loads(guard.IDENTITY_FILE.read_text())
        return guard.XichongInferenceSession(expected_checkpoint_identity=identity)

    def ready(self, session, **extra):
        value = dict(status='READY', robot=base.ROBOT_NAME, robot_id=base.ROBOT_ID,
                     model_loaded=True, model_path=guard.EXPECTED_MODEL_PATH,
                     checkpoint_identity=session.expected_checkpoint_identity,
                     inference_profile=base.INFERENCE_PROFILE,
                     model_actions_per_window=base.MODEL_ACTIONS_PER_WINDOW,
                     control_samples_per_action=base.CONTROL_SAMPLES_PER_ACTION,
                     runtime_variant=base.RUNTIME_VARIANT)
        value.update(extra)
        return value

    def send(self, session, payload, topic=None):
        message = types.SimpleNamespace(topic=topic or base.MQTT_AVAILABILITY_TOPIC,
                                        payload=json.dumps(payload).encode())
        session._on_message(session.client, None, message)

    def test_old_session_class_and_topics_unchanged(self):
        self.assertEqual(production.MQTT_REQUEST_TOPIC, '/wxf/agi1/xichong/request')
        self.assertEqual(production.XichongInferenceSession._publish.__globals__['MQTT_REQUEST_TOPIC'],
                         '/wxf/agi1/xichong/request')
        self.assertIsNot(base.XichongInferenceSession, production.XichongInferenceSession)

    def test_subscriptions_are_test_topics_only(self):
        session = self.make()
        session._on_connect(session.client, None, {}, 0)
        topics = [call.args[0] for call in session.client.subscribe.call_args_list]
        self.assertEqual(topics, [base.MQTT_AVAILABILITY_TOPIC, base.MQTT_STATUS_TOPIC])
        self.assertTrue(all('/xichong-faststart/' in topic for topic in topics))

    def test_valid_ready_enables_prepare_and_start_on_test_topic(self):
        session = self.make()
        self.send(session, self.ready(session))
        self.assertTrue(session.ready.is_set())
        for command in ('PREPARE', 'START'):
            session._publish(command)
            call = session.client.publish.call_args
            self.assertEqual(call.args[0], base.MQTT_REQUEST_TOPIC)
            request = json.loads(call.args[1])
            self.assertEqual(request['cmd'], command)
            self.assertEqual(request['runtime_variant'], 'faststart_20261104')
        self.assertFalse(session.operator_confirmation_required)

    def test_original_availability_does_not_make_test_session_ready(self):
        session = self.make()
        self.send(session, self.ready(session), production.MQTT_AVAILABILITY_TOPIC)
        self.assertFalse(session.ready.is_set())
        with self.assertRaises(RuntimeError):
            session._publish('PREPARE')
        session.client.publish.assert_not_called()

    def test_wrong_or_missing_variant_fails_before_prepare(self):
        for variant in (None, '', 'original'):
            with self.subTest(variant=variant):
                session = self.make()
                self.send(session, self.ready(session, runtime_variant=variant))
                self.assertFalse(session.ready.is_set())
                self.assertTrue(session.finished.is_set())
                with self.assertRaises(RuntimeError):
                    session._publish('PREPARE')
                session.client.publish.assert_not_called()

    def test_wrong_checkpoint_still_fails(self):
        session = self.make()
        bad = dict(session.expected_checkpoint_identity, checkpoint_fingerprint='0' * 64)
        self.send(session, self.ready(session, checkpoint_identity=bad))
        self.assertTrue(session.finished.is_set())
        self.assertFalse(session.ready.is_set())

    def test_busy_preserves_verified_identity_for_start(self):
        session = self.make()
        self.send(session, self.ready(session))
        self.send(session, dict(status='BUSY', robot=base.ROBOT_NAME, robot_id=base.ROBOT_ID))
        self.assertFalse(session.ready.is_set())
        session._publish('START')
        self.assertEqual(session.client.publish.call_args.args[0], base.MQTT_REQUEST_TOPIC)

    def test_cancel_allowed_after_failed_identity_uses_test_topic(self):
        session = self.make()
        self.send(session, self.ready(session, runtime_variant='wrong'))
        session._publish('CANCEL')
        call = session.client.publish.call_args
        self.assertEqual(call.args[0], base.MQTT_REQUEST_TOPIC)
        self.assertEqual(json.loads(call.args[1])['cmd'], 'CANCEL')

    def test_done_still_requires_robot_cleanup(self):
        session = self.make()
        self.send(session, self.ready(session))
        self.send(session, dict(status='DONE', task_id=session.task_id,
                                inference_profile=base.INFERENCE_PROFILE), base.MQTT_STATUS_TOPIC)
        self.assertEqual(session.result['status'], 'FAILED')

    def test_workflow_ast_identical_except_session_import(self):
        original_path = ROOT.parent / 'controller_source_20261104/test/work_vla_model_1030.py'
        original = ast.parse(original_path.read_text())
        new = ast.parse((HERE / 'work_vla_model_1030_faststart.py').read_text())
        for node in ast.walk(new):
            if isinstance(node, ast.ImportFrom) and node.module == 'xichong_inference_1030_faststart':
                node.module = 'xichong_inference_1030'
        self.assertEqual(ast.dump(new), ast.dump(original))


if __name__ == '__main__':
    unittest.main(verbosity=2)
