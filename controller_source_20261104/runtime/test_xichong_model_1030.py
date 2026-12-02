"""No MQTT connections: validate model identity and unchanged controller sequence."""
import ast
import copy
import inspect
import json
from pathlib import Path
import unittest

import xichong_inference_1030 as session


class Model1030ControllerTests(unittest.TestCase):
    def setUp(self):
        self.expected = json.loads(session.IDENTITY_FILE.read_text())

    def test_identity_file_matches_new_model(self):
        self.assertEqual(session.validate_checkpoint_identity(self.expected), self.expected)
        self.assertTrue(self.expected["model_path"].endswith("/model_1030"))

    def test_ready_requires_new_path_and_exact_fingerprint(self):
        payload = {"model_path": self.expected["model_path"], "checkpoint_identity": self.expected}
        self.assertEqual(session.validate_worker_checkpoint_identity(payload, self.expected), self.expected)
        bad = copy.deepcopy(payload)
        bad["checkpoint_identity"]["checkpoint_fingerprint"] = "0" * 64
        with self.assertRaises(ValueError):
            session.validate_worker_checkpoint_identity(bad, self.expected)
        bad = copy.deepcopy(payload)
        bad["model_path"] = "/home/huang/grr/g2_datasets/xichong_1017/checkpoint-5000"
        with self.assertRaises(ValueError):
            session.validate_worker_checkpoint_identity(bad, self.expected)

    def test_operator_intervention_is_disabled_by_default(self):
        parameters = inspect.signature(session.XichongInferenceSession).parameters
        self.assertIs(parameters["operator_confirmation_required"].default, False)

    def test_workflow_has_same_inference_pose_and_navigation_sequence(self):
        path = Path(__file__).parents[1] / "test/pick_place_vla_model_1030.py"
        text = path.read_text()
        ast.parse(text)
        self.assertIn("from xichong_inference_1030 import XichongInferenceSession", text)
        self.assertIn('G2.WBC("inference_pose")', text)
        self.assertIn("operator_confirmation_required=False", text)
        self.assertLess(text.index("inference_session.prepare()"), text.index("G2.GO(2)"))
        self.assertLess(text.index("G2.GO(2)"), text.index("inference_session.start_and_wait()"))


if __name__ == "__main__":
    unittest.main()
