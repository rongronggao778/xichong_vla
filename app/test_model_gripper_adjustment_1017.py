"""Replay recorded model grip adjustments without GDK or robot connections."""

import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(os.environ.get("XICHONG_TEST_ROOT", Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "runtime/agibot/tools"))
CONTRACT = Path(os.environ.get(
    "XICHONG_CONTRACT_CANDIDATE", ROOT / "runtime/agibot/tools/g2_continuous_contract.py"
))
spec = importlib.util.spec_from_file_location("gripper_adjustment_contract", CONTRACT)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


class ModelGripperAdjustment1017Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_path = Path(os.environ.get(
            "XICHONG_INCIDENT_FIXTURE", ROOT / "reclosing_incident_fixture_1017.json"
        ))
        cls.fixture = json.loads(fixture_path.read_text())

    def setUp(self):
        self.cfg = copy.deepcopy(self.fixture["profile.json"])
        self.anchor = copy.deepcopy(self.fixture["cycle_0002/settled_anchor.json"])

    def test_original_prefix_failure_reproduced_in_legacy_mode(self):
        self.cfg["release_position_gate"] = "station_match"
        for sequence in (3, 4, 5):
            with self.subTest(sequence=sequence):
                with self.assertRaisesRegex(ValueError, "coupled_reclosing_not_supported"):
                    contract.window(
                        self.anchor, self.fixture[f"cycle_{sequence:04}/request.json"], self.cfg
                    )

    def test_recorded_open_close_prefix_keeps_all_four_model_actions(self):
        request = self.fixture["cycle_0002/request.json"]
        target = contract.window(self.fixture["cycle_0002/anchor.json"], request, self.cfg)
        self.assertEqual(target["action_count"], 4)
        self.assertIsNone(target["boundary"])
        self.assertEqual(target["gripper_targets"][1::2], [r[7] for r in request["targets"][:4]])

    def test_all_three_previously_rejected_predictions_are_executable(self):
        for sequence in (3, 4, 5):
            with self.subTest(sequence=sequence):
                request = self.fixture[f"cycle_{sequence:04}/request.json"]
                target = contract.window(self.anchor, request, self.cfg)
                self.assertEqual(target["action_count"], 4)
                self.assertIsNone(target["boundary"])
                self.assertEqual(
                    target["gripper_targets"][1::2], [r[7] for r in request["targets"][:4]]
                )

    def test_feedback_verified_reclose_resumes_placement_without_release_reference(self):
        request = self.fixture["cycle_0003/request.json"]
        target = contract.window(self.anchor, request, self.cfg)
        state = contract.advance_workflow(
            self.anchor["workflow"], target, target["gripper_targets"][-1]
        )
        self.assertEqual(state, {"phase": "PLACEMENT", "release_reference": None})
        self.assertIsNone(contract.workflow_return_config(state, -0.004612, self.cfg))

    def test_actual_full_open_feedback_still_enters_returning(self):
        target = {"release_reference": self.anchor["workflow"]["release_reference"],
                  "gripper_targets": [-0.785]}
        state = contract.advance_workflow(self.anchor["workflow"], target, -0.785)
        self.assertEqual(state["phase"], "RETURNING")

    def test_actual_return_still_rejects_model_reclosing(self):
        self.anchor["workflow"]["phase"] = "RETURNING"
        self.anchor["end_state"]["right_end_state"]["end_states"][0]["position"] = -0.785
        with self.assertRaisesRegex(ValueError, "model_gripper_not_open_during_return"):
            contract.window(self.anchor, self.fixture["cycle_0003/request.json"], self.cfg)

    def test_gripper_range_and_nonfinite_checks_still_apply(self):
        for invalid in (0.1, -0.9, float("nan")):
            with self.subTest(invalid=invalid):
                request = copy.deepcopy(self.fixture["cycle_0003/request.json"])
                request["targets"][0][7] = invalid
                with self.assertRaises(ValueError):
                    contract.window(self.anchor, request, self.cfg)


if __name__ == "__main__":
    unittest.main()
