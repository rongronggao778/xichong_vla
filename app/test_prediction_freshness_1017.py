"""Bounded unsubmitted prediction discard tests; fake clock/model/robot only."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent / "runtime"))
from agibot.tools.g2_prediction_freshness import prediction_preflight
from test_submit_latency_1017 import Fixture


class FreshnessFixture(Fixture):
    def __init__(self, inference_ms):
        super().__init__(snapshots=[self.snapshot(stamp) for stamp in (100, 200, 300)])
        self.inference_times = iter(inference_ms)
        self.profile.update(execution_strategy="strict_fresh", max_observation_age_ms=750,
                            record_release_observations=False)
        for snapshot in self.snapshots:
            snapshot.metadata.update(sensor_age_at_capture_end_ms=60., capture_duration_ms=27.)
        self.post_submit_info = 0

    def infer(self, observation):
        self.events.append("infer:" + observation)
        self.clock.advance_ms(next(self.inference_times))
        return {"new_checkpoint_action": observation}, None

    def request(self, payload):
        if payload["op"] != "info":
            return super().request(payload)
        self.events.append("info")
        self.info_count += 1
        if self.info_count == 1:
            return self.ready(status="PREWARMED", ready=False)
        if not self.payloads:
            return self.ready()
        self.post_submit_info += 1
        if self.post_submit_info == 1:
            return self.ready(last_receipt=dict(sequence=0, status="COMPLETED"))
        return self.ready(result=dict(status="DONE", task_completed=True))


class PredictionFreshness1017Tests(unittest.TestCase):
    def test_upper_bound_uses_local_duration_and_server_capture_duration(self):
        result = prediction_preflight(dict(execution_strategy="strict_fresh", max_observation_age_ms=750),
                                      dict(sensor_age_at_capture_end_ms=60., capture_duration_ms=27.),
                                      1., 1.7)
        self.assertAlmostEqual(result["age_upper_bound_ms"], 733.)
        self.assertFalse(result["discard"])
        self.assertTrue(result["robot_freshness_check_required"])

    def test_original_profile_limits_are_preserved(self):
        for configured, expected in ((2000, 2000.), (750, 750.), (500, 500.)):
            result = prediction_preflight(dict(execution_strategy="strict_fresh", max_observation_age_ms=configured),
                                          dict(sensor_age_at_capture_end_ms=100., capture_duration_ms=20.), 1., 1.8)
            self.assertEqual(result["limit_ms"], expected)
            self.assertEqual(result["discard"], expected < 880)

    def test_missing_or_unreliable_metadata_keeps_robot_as_authority(self):
        profile = dict(execution_strategy="strict_fresh")
        for metadata in ({}, dict(sensor_age_at_capture_end_ms=-1, capture_duration_ms=20),
                         dict(sensor_age_at_capture_end_ms=10, capture_duration_ms=float("nan")),
                         dict(sensor_age_at_capture_end_ms=10, capture_duration_ms=5000)):
            self.assertIsNone(prediction_preflight(profile, metadata, 1., 1.5))

    def test_stationary_strategy_is_unaffected(self):
        self.assertIsNone(prediction_preflight(dict(execution_strategy="stationary_segmented"),
                          dict(sensor_age_at_capture_end_ms=900., capture_duration_ms=20.), 1., 2.))

    def test_cold_prediction_is_discarded_without_consuming_sequence_or_replaying_action(self):
        fixture = FreshnessFixture([800, 80])
        fixture.run()
        self.assertEqual(fixture.capture_count, 2)
        self.assertEqual(len(fixture.payloads), 1)
        self.assertEqual(fixture.payloads[0]["sequence"], 0)
        self.assertEqual(fixture.payloads[0]["source_snapshot_token"], "snapshot-200")
        discarded = fixture.report["discarded_predictions"]
        self.assertEqual(len(discarded), 1)
        self.assertEqual(discarded[0]["submit_attempts"], 0)
        self.assertEqual(discarded[0]["sequence"], 0)
        self.assertEqual(discarded[0]["request"]["source_snapshot_token"], "snapshot-100")
        self.assertEqual(discarded[0]["raw_action"]["new_checkpoint_action"], "snapshot-100")
        self.assertIn("stale_prediction_images", discarded[0])
        self.assertTrue(fixture.report["result"]["task_completed"])

    def test_three_stale_predictions_fail_with_zero_submissions(self):
        fixture = FreshnessFixture([800, 800, 800])
        with self.assertRaisesRegex(TimeoutError, "three fresh predictions"):
            fixture.run()
        self.assertEqual(fixture.capture_count, 3)
        self.assertEqual(fixture.payloads, [])
        self.assertEqual(fixture.report["cycles"], [])
        self.assertEqual(len(fixture.report["discarded_predictions"]), 3)
        self.assertEqual([p["prediction_attempt"] for p in fixture.report["discarded_predictions"]], [1, 2, 3])

    def test_no_metadata_falls_back_to_original_submit_path(self):
        fixture = FreshnessFixture([800])
        for snapshot in fixture.snapshots:
            snapshot.metadata.pop("capture_duration_ms")
        fixture.run()
        self.assertEqual(len(fixture.payloads), 1)
        self.assertNotIn("discarded_predictions", fixture.report)


if __name__ == "__main__":
    unittest.main()
