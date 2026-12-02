"""Full model chunks must preserve every row or reject without a partial path."""
import copy
import json
from pathlib import Path
import unittest

import run_agi1_inference as entry
from agibot.tools.g2_continuous_contract import (
    clean_return_path_limit,
    execution_dynamics_fraction,
    model_stationary_intent,
    profile,
    retime,
    retime_gripper,
    station_execution_horizon,
    window,
)
from agibot.tools.g2_groot_window_core import RIGHT_JOINTS
import numpy as np
from scipy.spatial.transform import Rotation
from agibot.tools.g2_gdk_coupled_packet import coupled_actions


class H16Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = profile(json.loads((entry.HERE / "profile.json").read_text()))
        self.cfg["subdivide_model_rotation"] = False
        ref = json.loads((entry.HERE / "reference_poses/xichong_agi1_initial_pose.json").read_text())
        pose = ref["target_right_pose_xyzw"]
        self.anchor = dict(aid=entry.ROBOT_ID, pose=pose, end_state={
            "right_end_state": {"end_states": [dict(position=0.)]}},
            workflow=dict(phase="PLACEMENT", release_reference=None))
        rows = [pose + [0.] for _ in range(16)]
        for i, row in enumerate(rows):
            row[0] += (i + 1) * .001
        self.request = dict(source_pose=pose, targets=rows)

    def test_large_rotation_subdivides_without_changing_model_targets(self):
        self.cfg["subdivide_model_rotation"] = True
        self.cfg["adaptive_station_horizon"] = False
        start = Rotation.from_quat(self.anchor["pose"][3:])
        for i, row in enumerate(self.request["targets"]):
            row[3:7] = (Rotation.from_rotvec([0, 0, np.deg2rad(5 if i % 2 == 0 else 0)]) * start).as_quat().tolist()
        result = window(self.anchor, self.request, self.cfg)
        n = result["samples_per_action"]
        self.assertEqual(n, 17)
        self.assertEqual(result["action_count"], 16)
        self.assertEqual(result["nominal_duration_s"], 1.6)
        previous = self.anchor["pose"]
        for point in result["trajectory"]:
            from agibot.tools.g2_continuous_contract import delta
            self.assertLessEqual(delta(previous, point[:7])[1], .3 + 1e-9)
            previous = point[:7]
        for i, row in enumerate(self.request["targets"]):
            np.testing.assert_allclose(result["trajectory"][(i + 1) * n - 1], row, atol=1e-12)
        packet = coupled_actions([[0.] * 7] * len(result["trajectory"]), result["gripper_targets"])
        self.assertEqual(len(packet), 272)

    def test_all_rows_preserved_in_order_and_coupled(self):
        result = window(self.anchor, self.request, dict(self.cfg, placement_release_actions=16))
        self.assertEqual(result["model_indices"], list(range(16)))
        self.assertEqual(result["discarded_indices"], [])
        self.assertEqual(len(result["trajectory"]), 128)
        for i, row in enumerate(self.request["targets"]):
            self.assertAlmostEqual(result["trajectory"][8 * i + 7][0], row[0])
        packet = coupled_actions([[0.] * 7] * 128, result["gripper_targets"])
        self.assertEqual(len(packet), 128)
        self.assertTrue(all("right_effector" in row for row in packet))

    def test_late_workspace_violation_rejects_entire_chunk(self):
        self.request["targets"][-1][1] = -1.
        with self.assertRaisesRegex(ValueError, "full_h16_rejected"):
            window(self.anchor, self.request, dict(self.cfg, placement_release_actions=16))

    def test_late_release_outside_station_rejects_entire_chunk(self):
        self.cfg["release_position_gate"] = "recorded_pose"
        self.request["targets"][-1][7] = -.5
        with self.assertRaisesRegex(ValueError, "release_intent_before_station"):
            window(self.anchor, self.request, dict(self.cfg, placement_release_actions=16))

    def test_h16_model_step_is_not_rejected_by_old_microstep_filter(self):
        self.request["targets"][-1][0] += .026
        result = window(self.anchor, self.request, dict(self.cfg, placement_release_actions=16))
        self.assertEqual(result["action_count"], 16)
        self.assertAlmostEqual(result["trajectory"][-1][0], self.request["targets"][-1][0])

    def test_partial_mode_cannot_masquerade_as_h16(self):
        for changed in (dict(max_actions=1), dict(split_first_target=True)):
            with self.assertRaises(ValueError):
                profile(dict(self.cfg, **changed))

    def test_proximity_selects_h16_h4_h4(self):
        center = np.asarray(self.cfg["station_pose"], float)
        for offset, expected in ((0.10, 16), (0.06, 4), (0.02, 4)):
            with self.subTest(offset=offset):
                start = center.copy()
                start[0] += offset
                rows = np.tile(np.r_[start, 0.], (16, 1))
                count, distance = station_execution_horizon(start, rows, self.cfg)
                self.assertEqual(count, expected)
                self.assertAlmostEqual(distance, offset)

    def test_segment_crossing_zone_is_detected(self):
        start = np.asarray(self.cfg["station_pose"], float)
        start[0] -= 0.10
        end = start.copy()
        end[0] += 0.20
        rows = np.tile(np.r_[end, 0.], (16, 1))
        count, distance = station_execution_horizon(start, rows, self.cfg)
        self.assertEqual(count, 4)
        self.assertAlmostEqual(distance, 0.)

    def test_return_uses_h16_inside_near_zone(self):
        center = np.asarray(self.cfg["station_pose"], float)
        for offset in (0.02, 0.06):
            start = center.copy()
            start[0] += offset
            rows = np.tile(np.r_[start, -0.785], (16, 1))
            count, distance = station_execution_horizon(
                start, rows, self.cfg, phase="RETURNING"
            )
            self.assertEqual(count, 16)
            self.assertAlmostEqual(distance, offset)

    def test_placement_uses_h16_far_and_h8_near_while_release_stays_h8(self):
        center = np.asarray(self.cfg["station_pose"], float)
        for offset, expected in ((0.02, 8), (0.10, 16)):
            start = center.copy()
            start[0] += offset
            rows = np.tile(np.r_[start, 0.], (16, 1))
            count, _ = station_execution_horizon(start, rows, self.cfg, phase="PLACEMENT")
            self.assertEqual(count, expected)
        start = center.copy()
        start[0] += 0.10
        rows = np.tile(np.r_[start, 0.], (16, 1))
        count, _ = station_execution_horizon(start, rows, self.cfg, phase="RELEASING")
        self.assertEqual(count, 8)

    def test_training_rate_timing_preserves_h8_and_h16_nominal_duration(self):
        joint_config = {
            "joints": [[
                {
                    "name": name,
                    "position": [-10.0, 10.0],
                    "velocity": 100.0,
                    "acceleration": 1000.0,
                }
                for name in RIGHT_JOINTS
            ]]
        }
        for count, expected in ((8, 0.8), (16, 1.6)):
            points = np.linspace(0.0, 0.01, count * 8)[:, None] * np.ones((1, 7))
            timing = retime(points, np.zeros(7), joint_config, count, self.cfg)
            self.assertEqual(timing["timing_mode"], "training_rate_with_physical_limits")
            self.assertAlmostEqual(timing["nominal_duration_s"], expected)
            self.assertAlmostEqual(timing["duration_s"], expected)
            self.assertFalse(timing["stretched_for_physical_limits"])

    def test_training_rate_stretches_only_when_physical_joint_limit_requires_it(self):
        joint_config = {
            "joints": [[
                {
                    "name": name,
                    "position": [-10.0, 10.0],
                    "velocity": 0.1,
                    "acceleration": 0.2,
                }
                for name in RIGHT_JOINTS
            ]]
        }
        points = np.linspace(0.0, 0.5, 8 * 8)[:, None] * np.ones((1, 7))
        timing = retime(points, np.zeros(7), joint_config, 8, self.cfg)
        self.assertGreater(timing["duration_s"], 0.8)
        self.assertTrue(timing["stretched_for_physical_limits"])
        self.assertLessEqual(timing["velocity_fraction"], 1.0)
        self.assertLessEqual(timing["acceleration_fraction"], 1.0)

    def test_station_contact_and_return_use_phase_specific_dynamics(self):
        for phase, distance, release, expected in (
            ("PLACEMENT", 0.035, False, 0.3),
            ("PLACEMENT", 0.10, True, 0.3),
            ("RELEASING", 0.10, False, 0.3),
            ("PLACEMENT", 0.10, False, 1.0),
            ("RETURNING", 0.02, True, 0.3),
        ):
            with self.subTest(phase=phase, distance=distance, release=release):
                fraction, near_release = execution_dynamics_fraction(
                    phase, distance, release, self.cfg
                )
                self.assertEqual(fraction, expected)
                self.assertEqual(near_release, expected == 0.3)

    def test_return_dynamics_configuration_is_required_and_bounded(self):
        missing = dict(self.cfg)
        missing.pop("return_joint_dynamics_fraction")
        with self.assertRaisesRegex(ValueError, "invalid return joint dynamics fraction"):
            profile(missing)
        with self.assertRaisesRegex(ValueError, "invalid return joint dynamics fraction"):
            profile(dict(self.cfg, return_joint_dynamics_fraction=1.0))

    def test_native_gripper_clock_uses_physical_limits(self):
        timing = retime_gripper(0.0, np.zeros(64), 0.8, self.cfg)
        self.assertAlmostEqual(timing["duration_s"], 0.8)
        self.assertFalse(timing["gripper_stretched_for_physical_limits"])
        fast_open = retime_gripper(0.0, np.linspace(0.0, -0.785, 64), 0.8, self.cfg)
        self.assertGreater(fast_open["duration_s"], 0.8)
        self.assertTrue(fast_open["gripper_stretched_for_physical_limits"])
        self.assertLessEqual(fast_open["gripper_velocity_fraction"], 1.0)
        self.assertLessEqual(fast_open["gripper_acceleration_fraction"], 1.0)

    def test_stationary_post_release_path_limit_is_clean_after_return_motion(self):
        returning = {"phase": "RETURNING", "release_reference": {"episode": "episode_000000"}}
        self.assertTrue(clean_return_path_limit(returning, -0.785, 1))
        self.assertFalse(clean_return_path_limit(returning, -0.785, 0))
        self.assertFalse(clean_return_path_limit(returning, 0.0, 2))
        self.assertFalse(
            clean_return_path_limit({"phase": "PLACEMENT", "release_reference": None}, -0.785, 2)
        )

    def test_initial_stationary_model_prefix_is_smoothed_to_its_model_endpoint(self):
        pose = np.asarray(self.anchor["pose"], float)
        rows = []
        for i in range(16):
            row = pose.copy()
            row[0] += (0.008 if i % 2 == 0 else -0.006) if i < 7 else 0.008
            rows.append([*row, 0.0])
        request = dict(source_pose=pose.tolist(), targets=rows)
        evidence = model_stationary_intent(
            self.anchor,
            request,
            self.cfg,
            "PLACEMENT",
            endpoint_limit_m=self.cfg["startup_smoothing_endpoint_m"],
        )
        self.assertTrue(evidence["stationary"])
        self.assertEqual(evidence["executable_actions"], 16)
        request["robot_smooth_stationary_intent"] = True
        target = window(self.anchor, request, self.cfg)
        xyz = np.asarray(target["trajectory"])[:, :3]
        self.assertTrue(np.all(np.diff(xyz[:, 0]) >= -1e-12))
        np.testing.assert_allclose(xyz[-1], rows[7][:3])
        self.assertLess(target["path_m"], target["model_stationary_smoothing"]["original_model_path_m"])

    def test_return_stationary_intent_uses_the_full_h16_endpoint(self):
        anchor = copy.deepcopy(self.anchor)
        anchor["end_state"]["right_end_state"]["end_states"][0]["position"] = -0.785
        anchor["workflow"] = dict(
            phase="RETURNING", release_reference=self.cfg["placement_references"][0]
        )
        pose = np.asarray(anchor["pose"], float)
        rows = [[*pose, -0.785] for _ in range(16)]
        rows[-1][0] += 0.016
        request = dict(source_pose=pose.tolist(), targets=rows)
        evidence = model_stationary_intent(anchor, request, self.cfg, "RETURNING")
        self.assertEqual(evidence["executable_actions"], 16)
        self.assertFalse(evidence["stationary"])

        rows[-1][0] = pose[0] + 0.0103
        evidence = model_stationary_intent(anchor, request, self.cfg, "RETURNING")
        self.assertTrue(evidence["stationary"])

    def test_h8_prefix_discards_tail_without_replaying_it(self):
        for offset, expected in ((0.06, 8), (0.02, 8)):
            with self.subTest(offset=offset):
                pose = list(self.cfg["station_pose"])
                pose[2] += offset
                anchor = copy.deepcopy(self.anchor)
                anchor["pose"] = pose
                request = dict(source_pose=pose, targets=[pose + [0.] for _ in range(16)])
                # A stale tail must not authorize opening or be sent later.
                request["targets"][-1][7] = -0.785
                result = window(anchor, request, self.cfg)
                self.assertEqual(result["action_count"], expected)
                self.assertEqual(len(result["trajectory"]), expected * 8)
                self.assertEqual(result["model_indices"], list(range(expected)))
                self.assertEqual(result["discarded_indices"], list(range(expected, 16)))
                self.assertIsNone(result["release_reference"])

    def test_short_horizon_still_rejects_unsafe_executed_action(self):
        pose = list(self.cfg["station_pose"])
        pose[2] += 0.02
        anchor = copy.deepcopy(self.anchor)
        anchor["pose"] = pose
        request = dict(source_pose=pose, targets=[pose + [0.] for _ in range(16)])
        request["targets"][0][1] = -1.
        with self.assertRaisesRegex(ValueError, "full_h16_rejected"):
            window(anchor, request, self.cfg)

    def test_invalid_adaptive_settings_rejected(self):
        for changes in (
            dict(station_close_radius_m=0.09),
            dict(station_near_actions=0),
            dict(station_close_actions=5),
            dict(station_near_radius_m=float("nan")),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                profile(dict(self.cfg, **changes))

    def rotation_request(self):
        pose = list(self.cfg["station_pose"])
        pose[2] += 0.06
        anchor = copy.deepcopy(self.anchor)
        anchor["pose"] = pose
        rows = [pose + [0.] for _ in range(16)]
        for i, row in enumerate(rows):
            angle = (0.3, 0.6, 4.0)[min(i, 2)]
            row[3:7] = (
                Rotation.from_quat(pose[3:])
                * Rotation.from_rotvec([0., 0., np.deg2rad(angle)])
            ).as_quat().tolist()
        return anchor, dict(source_pose=pose, targets=rows)

    def test_h8_rotation_jump_executes_only_checked_two_row_prefix(self):
        anchor, request = self.rotation_request()
        result = window(anchor, request, self.cfg)
        self.assertEqual(result["requested_horizon_actions"], 8)
        self.assertEqual(result["execution_horizon_actions"], 2)
        self.assertTrue(result["rotation_prefix_reobserve"])
        self.assertEqual(result["boundary"], dict(index=2, reason="window_rotation_limit"))
        self.assertEqual(result["model_indices"], [0, 1])
        self.assertEqual(result["fully_reached_model_indices"], [0, 1])
        self.assertEqual(result["discarded_indices"], list(range(2, 16)))
        self.assertEqual(len(result["trajectory"]), 16)
        self.assertIsNone(result["partial_model_target"])
        self.assertIsNone(result["release_reference"])
        np.testing.assert_allclose(result["trajectory"][-1][:7], request["targets"][1][:7])

    def test_first_rotation_jump_has_no_executable_prefix(self):
        anchor, request = self.rotation_request()
        request["targets"][0][3:7] = request["targets"][2][3:7]
        with self.assertRaisesRegex(ValueError, "accepted=0/8"):
            window(anchor, request, self.cfg)

    def test_rotation_prefix_does_not_authorize_workspace_failure(self):
        anchor, request = self.rotation_request()
        request["targets"][2][1] = -1.
        with self.assertRaisesRegex(ValueError, "workspace_limit"):
            window(anchor, request, self.cfg)

    def test_rotation_prefix_does_not_authorize_release_outside_station(self):
        self.cfg["release_position_gate"] = "recorded_pose"
        anchor, request = self.rotation_request()
        request["targets"][2][7] = -.5
        with self.assertRaisesRegex(ValueError, "release_intent_before_station"):
            window(anchor, request, self.cfg)

    def test_model_output_release_does_not_require_recorded_placement_pose(self):
        pose = list(self.cfg["station_pose"])
        pose[0] += .025
        anchor = copy.deepcopy(self.anchor)
        anchor["pose"] = pose
        rows = [pose + [-.15] for _ in range(16)]
        result = window(anchor, dict(source_pose=pose, targets=rows), self.cfg)
        self.assertLess(result["gripper_targets"][-1], -.03)
        self.assertIsNotNone(result["release_reference"])

    def test_strict_h16_without_adaptation_still_rejects_rotation_tail(self):
        anchor, request = self.rotation_request()
        with self.assertRaisesRegex(ValueError, "accepted=2/16"):
            window(anchor, request, dict(self.cfg, adaptive_station_horizon=False))


if __name__ == "__main__":
    unittest.main()
