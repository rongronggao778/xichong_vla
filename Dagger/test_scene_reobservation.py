"""Scene vetoes discard predictions; hardware/transport failures stay fatal."""
import json
import socket
import struct
import unittest

import run_agi1_inference
from agibot.tools.g2_continuous_contract import (
    SceneChangedError, stop_after_prediction_rejection, validate_scene_scores,
)
from agibot.tools.g2_groot_live_observation_client import SCHEMA, _request_on_connection


class SceneReobservationTests(unittest.TestCase):
    def test_head_trial_does_not_relax_wrist_or_mean(self):
        scores = {name: dict(mean_abs_8bit=4.6, fraction_pixels_gt20=.005)
                  for name in ("head_color_rgb", "hand_right_rgb")}
        scores["head_color_rgb"]["fraction_pixels_gt20"] = .012
        self.assertEqual(validate_scene_scores(scores, head_fraction_limit=.015), [])
        scores["hand_right_rgb"]["fraction_pixels_gt20"] = .011
        with self.assertRaises(SceneChangedError):
            validate_scene_scores(scores, head_fraction_limit=.015)
        scores["hand_right_rgb"]["fraction_pixels_gt20"] = .005
        scores["head_color_rgb"]["mean_abs_8bit"] = 6.01
        with self.assertRaises(SceneChangedError):
            validate_scene_scores(scores, head_fraction_limit=.015)
        scores["head_color_rgb"].update(mean_abs_8bit=4.6, fraction_pixels_gt20=.016)
        with self.assertRaises(SceneChangedError):
            validate_scene_scores(scores, head_fraction_limit=.015)

    def test_invalid_trial_threshold_rejected(self):
        for limit in (.009, .021, float("nan"), True):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                validate_scene_scores({}, head_fraction_limit=limit)

    def test_threshold_unchanged(self):
        scores = {name: dict(mean_abs_8bit=4.61, fraction_pixels_gt20=.01036)
                  for name in ("head_color_rgb", "hand_right_rgb")}
        with self.assertRaises(SceneChangedError):
            validate_scene_scores(scores)

    def response(self, code, operation):
        client, server = socket.socketpair()
        try:
            body = json.dumps(dict(schema=SCHEMA, status="ERROR", error_code=code, error="veto")).encode()
            server.sendall(struct.pack("!I", len(body)) + body)
            return _request_on_connection(client, operation)
        finally:
            client.close()
            server.close()

    def test_scene_error_allows_bounded_reobservation(self):
        with self.assertRaises(ValueError) as caught:
            self.response("SCENE_CHANGED", dict(op="verify_stationary"))
        cfg = dict(max_rejections=3)
        self.assertFalse(stop_after_prediction_rejection(caught.exception, 1, cfg))
        self.assertFalse(stop_after_prediction_rejection(caught.exception, 2, cfg))
        self.assertTrue(stop_after_prediction_rejection(caught.exception, 3, cfg))

    def test_other_failures_stay_fatal(self):
        for code, op in (("BRIDGE_ERROR", "verify_stationary"), ("SCENE_CHANGED", "snapshot")):
            with self.subTest(code=code, op=op), self.assertRaises(RuntimeError):
                self.response(code, dict(op=op))


if __name__ == "__main__":
    unittest.main()
