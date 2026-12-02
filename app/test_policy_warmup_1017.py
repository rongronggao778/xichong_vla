"""CPU fake warmup tests: no NumPy, policy server, broker, dataset or robot."""
import copy
import math
import unittest

from g2_xichong_policy_warmup import EXPECTED_MODEL_PATH, warm_resident_policy


IDENTITY = dict(schema=1, model_path=EXPECTED_MODEL_PATH, checkpoint_fingerprint="a" * 64)


class Targets:
    shape = (16, 8)

    def __init__(self):
        self.rows = [[0., 0., 0., 0., 0., 0., 1., -.76] for _ in range(16)]

    def tolist(self):
        return copy.deepcopy(self.rows)


class Contract:
    horizon = 16

    def __init__(self):
        self.calls = []
        self.targets = Targets()

    def validate_checkpoint(self, path):
        self.calls.append(("checkpoint", str(path)))
        return {"model_path": str(path)}

    def validate_modality(self, modality):
        self.calls.append(("modality", modality))
        if modality != "expected_modality":
            raise ValueError("wrong modality")

    def decode(self, action, pose):
        self.calls.append(("decode", action, pose))
        return self.targets


class Policy:
    def __init__(self):
        self.observations = []
        self.closed = False
        self.ping_result = True
        self.modality = "expected_modality"
        self.error = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def ping(self):
        return self.ping_result

    def get_modality_config(self):
        return self.modality

    def get_action(self, observation):
        if self.error:
            raise self.error
        self.observations.append(observation)
        return {"fake_action": True}, {"no_robot": True}


class PolicyWarmup1017Tests(unittest.TestCase):
    def setUp(self):
        self.policy = Policy()
        self.contract = Contract()
        self.config = dict(model_path=EXPECTED_MODEL_PATH, policy_port=5567)
        self.observation = {"recorded_input": True}
        self.pose = [0, 0, 0, 0, 0, 0, 1]
        self.sample = dict(kind="recorded_training_episode", frame_index=0, episode="offline-fixture")
        self.identities = []

    def validate_identity(self, policy, model_path):
        self.identities.append((policy, model_path))
        return dict(IDENTITY)

    def run_warmup(self, **overrides):
        options = dict(policy=self.policy, contract=self.contract,
                       observation_loader=lambda: (self.observation, self.pose, self.sample),
                       identity_validator=self.validate_identity)
        options.update(overrides)
        return warm_resident_policy(self.config, **options)

    def test_exactly_two_recorded_predictions_and_decodes(self):
        report = self.run_warmup()
        self.assertEqual(self.policy.observations, [self.observation, self.observation])
        self.assertEqual(len([call for call in self.contract.calls if call[0] == "decode"]), 2)
        self.assertEqual(len(self.identities), 2)
        self.assertEqual(report["checkpoint_identity"], IDENTITY)
        self.assertEqual(len(report["calls"]), 2)
        for call in report["calls"]:
            self.assertEqual(call["target_shape"], [16, 8])
            self.assertGreaterEqual(call["inference_ms"], 0)
        for key in ("robot_connections_opened", "mqtt_connections_opened", "motor_commands_sent", "action_submissions"):
            self.assertEqual(report[key], 0)
        self.assertFalse(self.policy.closed)

    def test_factory_connects_only_to_loopback_and_closes(self):
        calls = []
        def factory(*args, **kwargs):
            calls.append((args, kwargs))
            return self.policy
        self.run_warmup(policy=None, policy_factory=factory)
        self.assertEqual(calls, [(("127.0.0.1", 5567), {"timeout_ms": 60000})])
        self.assertTrue(self.policy.closed)

    def test_ping_failure_never_calls_prediction(self):
        self.policy.ping_result = False
        with self.assertRaises(RuntimeError):
            self.run_warmup()
        self.assertEqual(self.policy.observations, [])

    def test_modality_failure_never_calls_prediction(self):
        self.policy.modality = "wrong"
        with self.assertRaises(ValueError):
            self.run_warmup()
        self.assertEqual(self.policy.observations, [])

    def test_identity_failure_never_calls_prediction(self):
        def invalid(*args):
            raise RuntimeError("wrong checkpoint")
        with self.assertRaises(RuntimeError):
            self.run_warmup(identity_validator=invalid)
        self.assertEqual(self.policy.observations, [])

    def test_changed_identity_after_predictions_is_rejected(self):
        identities = iter([IDENTITY, {**IDENTITY, "checkpoint_fingerprint": "b" * 64}])
        with self.assertRaisesRegex(RuntimeError, "changed"):
            self.run_warmup(identity_validator=lambda *args: next(identities))

    def test_invalid_decoded_shape_stops_after_first_prediction(self):
        self.contract.targets.shape = (1, 8)
        with self.assertRaises(ValueError):
            self.run_warmup()
        self.assertEqual(len(self.policy.observations), 1)

    def test_nonfinite_and_invalid_quaternion_are_rejected(self):
        for value, index in ((math.nan, 0), (math.inf, 0), (2., 6)):
            self.contract.targets = Targets()
            self.contract.targets.rows[0][index] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.run_warmup()

    def test_non_frame_zero_or_nonrecorded_inputs_are_rejected(self):
        for sample in (dict(kind="recorded_training_episode", frame_index=1), dict(kind="live", frame_index=0)):
            self.sample = sample
            with self.assertRaises(ValueError):
                self.run_warmup()
        self.assertEqual(self.policy.observations, [])

    def test_invalid_config_never_uses_factory(self):
        for key, value in (("model_path", "/old/model"), ("policy_port", True),
                           ("policy_port", 70000), ("policy_warmup_timeout_ms", 0)):
            config = dict(self.config)
            config[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                warm_resident_policy(config, policy_factory=lambda *a, **k: self.fail("connected"))

    def test_prediction_error_propagates_and_closes_owned_client(self):
        self.policy.error = TimeoutError("offline warmup timeout")
        with self.assertRaises(TimeoutError):
            self.run_warmup(policy=None, policy_factory=lambda *a, **k: self.policy)
        self.assertTrue(self.policy.closed)

    def test_inputs_are_not_mutated(self):
        before = copy.deepcopy((self.observation, self.pose, self.sample))
        self.run_warmup()
        self.assertEqual((self.observation, self.pose, self.sample), before)


if __name__ == "__main__":
    unittest.main()
