"""Local H8x2 profile checks; no network, model, or robot commands."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_agi1_inference_h8x2 as entry


sys.path.insert(0, str(entry.RUNTIME / "agibot/tools"))
from agibot.tools.g2_continuous_contract import retime, window
from agibot.tools.g2_groot_window_core import RIGHT_JOINTS


class H8x2Tests(unittest.TestCase):
    def test_entry_selects_an_isolated_h8x2_profile(self):
        launcher, _, settings = entry.configuration()
        self.assertEqual(settings["max_actions"], 8)
        self.assertFalse(settings["full_h16"])
        self.assertFalse(settings["adaptive_station_horizon"])
        self.assertEqual(settings["interpolation_substeps_per_model_action"], 2)
        self.assertEqual(settings["interpolation_control_period_s"], 0.1)
        self.assertEqual(settings["stationary_settle_ms"], 200)
        self.assertEqual(settings["max_observation_age_ms"], 2000)
        self.assertEqual(settings["max_planning_ms"], 1000)
        self.assertEqual(settings["execution_strategy"], "strict_fresh")
        self.assertFalse(settings["robot_local_verification"])
        self.assertFalse(settings["native_collision_detection_enabled"])
        self.assertEqual(
            launcher.ROBOT_FILES["continuous_profile.json"].resolve(), entry.PROFILE.resolve()
        )

    def test_eight_model_rows_become_sixteen_continuous_control_rows(self):
        _, _, cfg = entry.configuration()
        reference = json.loads(
            (entry.HERE / "reference_poses/xichong_agi1_initial_pose.json").read_text()
        )
        pose = reference["target_right_pose_xyzw"]
        anchor = {
            "aid": entry.ROBOT_ID,
            "pose": pose,
            "end_state": {"right_end_state": {"end_states": [{"position": 0.0}]}},
            "workflow": {"phase": "PLACEMENT", "release_reference": None},
        }
        rows = [pose + [0.0] for _ in range(16)]
        for index, row in enumerate(rows):
            row[0] += (index + 1) * 0.001
        result = window(anchor, {"source_pose": pose, "targets": rows}, cfg)
        self.assertEqual(result["action_count"], 8)
        self.assertEqual(result["samples_per_action"], 2)
        self.assertEqual(len(result["trajectory"]), 16)
        self.assertEqual(result["model_indices"], list(range(8)))

    def test_h8x2_nominal_duration_is_1p6_seconds(self):
        _, _, cfg = entry.configuration()
        limits = [
            {"name": name, "position": [-3.0, 3.0], "velocity": 2.0, "acceleration": 5.0}
            for name in RIGHT_JOINTS
        ]
        q0 = np.zeros(7)
        points = np.tile(q0, (16, 1))
        result = retime(points, q0, {"joints": [limits]}, 8, cfg)
        self.assertEqual(result["nominal_duration_s"], 1.6)
        self.assertGreaterEqual(result["duration_s"], 1.6)


if __name__ == "__main__":
    unittest.main()
