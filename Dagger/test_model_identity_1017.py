"""Offline checkpoint identity and stale-worker checks; no GPU, MQTT or robot."""

import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "runtime"))

import agi1_xichong_mqtt_worker as worker
from agibot.tools.g2_xichong_policy_identity import checkpoint_identity, validate_resident_policy


class CheckpointIdentityTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.model = self.root / "checkpoint-5000"
        self.model.mkdir()
        (self.model / "config.json").write_text('{"model_type":"groot"}')
        (self.model / "model.safetensors").write_bytes(b"test weights")

    def test_same_checkpoint_and_symlink_have_the_same_identity(self):
        alias = self.root / "model"
        alias.symlink_to(self.model, target_is_directory=True)
        policy = MagicMock()
        policy.call_endpoint.return_value = checkpoint_identity(self.model)
        self.assertEqual(validate_resident_policy(policy, alias), checkpoint_identity(self.model))
        policy.call_endpoint.assert_called_once_with("get_checkpoint_identity", requires_input=False)

    def test_old_model_with_matching_modality_cannot_be_reused(self):
        policy = MagicMock()
        policy.call_endpoint.return_value = {
            **checkpoint_identity(self.model), "model_path": "/old/checkpoint-30000/model",
        }
        with self.assertRaisesRegex(RuntimeError, "checkpoint mismatch"):
            validate_resident_policy(policy, self.model)

    def test_replacing_weights_in_place_invalidates_identity(self):
        policy = MagicMock()
        policy.call_endpoint.return_value = checkpoint_identity(self.model)
        (self.model / "model.safetensors").write_bytes(b"replacement weights")
        with self.assertRaisesRegex(RuntimeError, "checkpoint mismatch"):
            validate_resident_policy(policy, self.model)

    def test_unidentifiable_legacy_policy_requires_restart(self):
        policy = MagicMock()
        policy.call_endpoint.side_effect = RuntimeError("Unknown endpoint")
        with self.assertRaisesRegex(RuntimeError, "restart the AGI1 worker"):
            validate_resident_policy(policy, self.model)

    def test_changed_worker_config_requires_restart(self):
        config_path = self.root / "config.json"
        config = {"model_path": str(self.model), "policy_port": 5567}
        config_path.write_text(json.dumps(config))
        loaded = checkpoint_identity(self.model)
        with patch.object(worker, "CONFIG", config_path):
            worker.require_current_model(config, loaded)
            config_path.write_text(json.dumps({**config, "policy_port": 5568}))
            with self.assertRaisesRegex(RuntimeError, "restart the MQTT worker"):
                worker.require_current_model(config, loaded)

    def test_changed_worker_model_path_requires_restart(self):
        config_path = self.root / "config.json"
        config = {"model_path": str(self.model), "policy_port": 5567}
        other = self.root / "checkpoint-6000"
        other.mkdir()
        config_path.write_text(json.dumps({**config, "model_path": str(other)}))
        with patch.object(worker, "CONFIG", config_path):
            with self.assertRaisesRegex(RuntimeError, "restart the MQTT worker"):
                worker.require_current_model(config, checkpoint_identity(self.model))

    def test_saved_identity_follows_the_loaded_model(self):
        config = {"model_path": str(self.model), "policy_port": 5567}
        state = self.root / "resident_runtime.json"
        with patch.object(worker, "RUNTIME_STATE", state):
            worker.save_runtime_state(MagicMock(pid=123), None, None, None, config=config)
        identity = json.loads(state.read_text())["policy_identity"]
        self.assertEqual(identity, {"model_path": str(self.model.resolve()), "policy_port": 5567})

    def _policy_tokens(self, record, *, port="5567", model="/old/checkpoint-30000/model", script=None):
        script = script or str(worker.RUNTIME / "gr00t/eval/run_gr00t_server.py")
        command = "\0".join(["python", script, "--model-path", model, "--port", port]) + "\0"
        with (
            patch.object(Path, "exists", return_value=True),
            patch.object(Path, "read_bytes", return_value=command.encode()),
        ):
            return worker.recorded_policy_tokens(123, record, {"policy_port": 5567})

    def test_legacy_record_can_recover_old_model_for_exact_server_and_port(self):
        tokens = self._policy_tokens({})
        self.assertEqual(tokens[1:], ("/old/checkpoint-30000/model", "5567"))

    def test_saved_old_model_is_used_during_cleanup_after_config_update(self):
        record = {"policy_identity": {"model_path": "/old/checkpoint-30000/model", "policy_port": 5567}}
        self.assertEqual(self._policy_tokens(record)[1], "/old/checkpoint-30000/model")

    def test_recycled_pid_with_another_port_or_checkpoint_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            self._policy_tokens({}, port="15567")
        record = {"policy_identity": {"model_path": "/expected/model", "policy_port": 5567}}
        with self.assertRaisesRegex(RuntimeError, "checkpoint identity changed"):
            self._policy_tokens(record)

    def test_recycled_pid_running_another_script_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "identity changed"):
            self._policy_tokens({}, script="/another/run_gr00t_server.py")

    def test_parallel_tree_is_rejected_before_it_can_displace_the_mqtt_worker(self):
        with socket.socket() as occupied:
            occupied.bind(("127.0.0.1", 0))
            occupied.listen()
            config = {
                "model_path": str(self.model),
                "policy_port": occupied.getsockname()[1],
            }
            with (
                patch.object(worker, "static_checks", return_value=(config, {})),
                patch.object(worker, "STATE_DIR", self.root / "state"),
                patch.object(worker, "cleanup_recorded_runtime") as cleanup,
                patch.object(worker.mqtt, "Client", create=True) as mqtt_client,
                patch.object(sys, "argv", ["agi1_xichong_mqtt_worker.py"]),
            ):
                with self.assertRaisesRegex(RuntimeError, "already in use"):
                    worker.main()
                cleanup.assert_called_once_with(config)
                mqtt_client.assert_not_called()


if __name__ == "__main__":
    unittest.main()
