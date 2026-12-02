"""Local H4x2 profile checks; no network, model, or robot commands."""

import json
import sys
import time
import unittest

import run_agi1_inference_h4x2 as entry
sys.path.insert(0, str(entry.RUNTIME / "agibot/robot"))
sys.path.insert(0, str(entry.RUNTIME / "agibot/tools"))
from agibot.robot.g2_groot_continuous import AnchorChangedError, require_anchor
from agibot.robot.g2_abs_joint_micro_test import StaleFeedbackError, wait_fresh_feedback
from agibot.robot.g2_groot_right_observation_bridge import _state_camera_anchor_ns
from agibot.scripts.run_agi2_continuous import synchronized_snapshot
from agibot.tools.g2_continuous_contract import retime, window
from agibot.tools.g2_groot_window_core import RIGHT_JOINTS
import numpy as np


class H4x2Tests(unittest.TestCase):
    def test_state_camera_anchor_minimizes_worst_case_skew(self):
        tf_ns = 1_000_000_000
        joint_ns = tf_ns + 20_000_000
        anchor_ns = _state_camera_anchor_ns(tf_ns, joint_ns)
        self.assertEqual(anchor_ns, tf_ns + 10_000_000)
        self.assertEqual(abs(anchor_ns - tf_ns), abs(anchor_ns - joint_ns))

    def test_state_camera_anchor_rejects_missing_timestamp(self):
        with self.assertRaisesRegex(RuntimeError, "timestamp is missing"):
            _state_camera_anchor_ns(0, 1_000_000_000)

    def test_runtime_feedback_wait_recovers_without_relaxing_sample_limit(self):
        calls = []
        retries = []

        def read():
            calls.append(len(calls) + 1)
            if len(calls) < 4:
                raise StaleFeedbackError("TF_age_ms=108.681")
            return "fresh-under-100ms"

        result = wait_fresh_feedback(
            read,
            timeout_s=0.3,
            poll_interval_s=0.001,
            on_stale=lambda error, attempt, elapsed: retries.append(
                (str(error), attempt, elapsed)
            ),
        )
        self.assertEqual(result, "fresh-under-100ms")
        self.assertEqual(len(calls), 4)
        self.assertEqual([item[1] for item in retries], [1, 2, 3])

    def test_runtime_feedback_wait_still_fails_after_bounded_deadline(self):
        started = time.monotonic()
        with self.assertRaisesRegex(StaleFeedbackError, "TF_age_ms"):
            wait_fresh_feedback(
                lambda: (_ for _ in ()).throw(StaleFeedbackError("TF_age_ms=301.000")),
                timeout_s=0.03,
                poll_interval_s=0.005,
            )
        elapsed = time.monotonic() - started
        self.assertGreaterEqual(elapsed, 0.025)
        self.assertLess(elapsed, 0.2)

    def test_runtime_retry_path_cannot_repeat_go_or_queue_an_action(self):
        executor = (entry.RUNTIME / "agibot/robot/g2_groot_continuous.py").read_text()
        retry_helper = executor.split("def wait_task_feedback", 1)[1].split(
            "\ndef passive_feedback", 1
        )[0]
        self.assertIn("timeout_s=RUNTIME_FRESH_FEEDBACK_WAIT_S", retry_helper)
        self.assertIn("poll_interval_s=RUNTIME_FRESH_FEEDBACK_POLL_S", retry_helper)
        self.assertNotIn("send_queue", retry_helper)
        self.assertNotIn("atomic_write", retry_helper)
        self.assertEqual(executor.count('atomic_write(job / "go"'), 1)

    def test_transient_state_camera_skew_retries_without_relaxing_limit(self):
        class Robot:
            calls = 0

            def get_snapshot(self):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError(
                        "state-camera timestamp skew 56.485 ms exceeds 50.000 ms"
                    )
                return "synchronized"

        robot = Robot()
        self.assertEqual(synchronized_snapshot(robot), "synchronized")
        self.assertEqual(robot.calls, 2)

    def test_snapshot_retry_does_not_hide_other_bridge_failures(self):
        class Robot:
            calls = 0

            def get_snapshot(self):
                self.calls += 1
                raise RuntimeError("camera service unavailable")

        robot = Robot()
        with self.assertRaisesRegex(RuntimeError, "camera service unavailable"):
            synchronized_snapshot(robot)
        self.assertEqual(robot.calls, 1)

    def test_entry_selects_an_isolated_h4x2_profile(self):
        launcher, _, settings = entry.configuration()
        self.assertEqual(settings["max_actions"], 4)
        self.assertFalse(settings["full_h16"])
        self.assertFalse(settings["adaptive_station_horizon"])
        self.assertEqual(settings["interpolation_substeps_per_model_action"], 2)
        self.assertEqual(settings["interpolation_control_period_s"], 0.1)
        self.assertEqual(settings["execution_strategy"], "strict_fresh")
        self.assertFalse(settings["robot_local_verification"])
        self.assertEqual(settings["max_planning_ms"], 500)
        self.assertEqual(settings["max_observation_age_ms"], 750)
        self.assertEqual(settings["stationary_settle_ms"], 200)
        self.assertEqual(settings["hold_translation_tolerance_m"], 0.0005)
        self.assertFalse(settings["native_collision_detection_enabled"])
        self.assertEqual(
            launcher.ROBOT_FILES["continuous_profile.json"].resolve(), entry.PROFILE.resolve()
        )

    def test_four_model_rows_become_eight_continuous_control_rows(self):
        _, _, cfg = entry.configuration()
        reference = json.loads(
            (entry.HERE / "reference_poses/xichong_agi1_initial_pose.json").read_text()
        )
        pose = reference["target_right_pose_xyzw"]
        anchor = dict(
            aid=entry.ROBOT_ID,
            pose=pose,
            end_state={"right_end_state": {"end_states": [dict(position=0.0)]}},
            workflow=dict(phase="PLACEMENT", release_reference=None),
        )
        rows = [pose + [0.0] for _ in range(16)]
        for index, row in enumerate(rows):
            row[0] += (index + 1) * 0.001
        result = window(anchor, dict(source_pose=pose, targets=rows), cfg)
        self.assertEqual(result["action_count"], 4)
        self.assertEqual(result["samples_per_action"], 2)
        self.assertEqual(len(result["trajectory"]), 8)
        self.assertEqual(result["model_indices"], [0, 1, 2, 3])

    def test_retime_accepts_two_samples_per_model_row(self):
        _, _, cfg = entry.configuration()
        limits = []
        for name in RIGHT_JOINTS:
            limits.append(
                dict(
                    name=name,
                    position=[-3.0, 3.0],
                    velocity=2.0,
                    acceleration=5.0,
                )
            )
        q0 = np.zeros(7)
        points = np.tile(q0, (8, 1))
        result = retime(points, q0, {"joints": [limits]}, 4, cfg)
        self.assertEqual(result["nominal_duration_s"], 0.8)
        self.assertGreaterEqual(result["duration_s"], 0.8)

    def test_every_robot_monitor_uses_the_selected_collision_policy(self):
        executor = (
            entry.RUNTIME / "agibot/robot/g2_groot_continuous.py"
        ).read_text()
        observation = (
            entry.RUNTIME / "agibot/robot/g2_groot_right_observation_bridge.py"
        ).read_text()
        self.assertEqual(executor.count("MonitoredRobot("), 2)
        self.assertEqual(
            executor.count('cfg.get("native_collision_detection_enabled", True)'),
            2,
        )
        self.assertIn('Path(__file__).with_name("continuous_profile.json")', observation)
        self.assertIn('profile.get(\n                "native_collision_detection_enabled", True', observation)

    def test_sender_does_not_reapply_freshness_boundary_after_go(self):
        executor = (
            entry.RUNTIME / "agibot/robot/g2_groot_continuous.py"
        ).read_text()
        sender = executor.split("def sender(root, cfg, incoming, stop):", 1)[1].split(
            "\ndef main():", 1
        )[0]
        after_go = sender.split('while not (job / "go").exists():', 1)[1]
        self.assertNotIn("ages(", after_go)
        self.assertIn('request["observation_ns"]', after_go)

    def test_sender_handoff_does_not_reapply_completed_plan_age_limit(self):
        executor = (
            entry.RUNTIME / "agibot/robot/g2_groot_continuous.py"
        ).read_text()
        sender = executor.split("def sender(root, cfg, incoming, stop):", 1)[1].split(
            "\ndef main():", 1
        )[0]
        self.assertNotIn("ages(", sender)
        handoff = executor.split("send_queue.put_nowait(str(job))", 1)[1].split(
            "# Motion is allowed only after", 1
        )[0]
        self.assertNotIn("ages(", handoff)

    def test_fast_profile_accepts_recorded_submillimeter_post_motion_drift(self):
        anchor = {
            "pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "joints": {"states": [{"name": "joint", "position": 0.0}]},
        }
        observed = np.asarray([0.000271174, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        with self.assertRaises(AnchorChangedError):
            require_anchor(anchor, observed, {"joint": 0.0}, 0.0002)
        require_anchor(anchor, observed, {"joint": 0.0}, 0.0005)


if __name__ == "__main__":
    unittest.main()
