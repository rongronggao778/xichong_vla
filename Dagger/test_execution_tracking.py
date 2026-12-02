"""Full H8/H16 tracking is diagnostic while native faults remain authoritative."""
import unittest

import run_agi1_inference
import numpy as np
from agibot.robot.g2_abs_joint_micro_test import point_to_path_max_axis
from agibot.tools.g2_continuous_contract import check_execution_tracking


class ExecutionTrackingTests(unittest.TestCase):
    cfg = dict(full_h16=True, max_window_rotation_deg=38.4)

    def test_recorded_cartesian_rejection_passes_joint_tracking(self):
        check_execution_tracking(.001085959411937318, .0031252458435595955, 0., self.cfg)

    def test_full_h16_joint_deviation_is_diagnostic(self):
        check_execution_tracking(0., .005862, 0., self.cfg)

    def test_non_h16_joint_deviation_still_stops(self):
        with self.assertRaisesRegex(RuntimeError, "single-joint trajectory deviation"):
            check_execution_tracking(0., .005001, 0., dict(self.cfg, full_h16=False))

    def test_recorded_multijoint_aggregate_does_not_false_stop(self):
        residual = np.array(
            [-0.0035067445, 0.0004124138, -0.0007587310, 0.0022403867,
             0.0006146847, -0.0031703334, 0.0007140902]
        )
        self.assertGreater(np.linalg.norm(residual), 0.005)
        path = np.array([[0.] * 7, [1.] * 7])
        observed = path[0] + residual
        maximum = point_to_path_max_axis(observed, path)
        self.assertLess(maximum, 0.005)
        check_execution_tracking(0., maximum, 0., self.cfg)

    def test_rotation_envelope_still_stops(self):
        with self.assertRaisesRegex(RuntimeError, "rotation envelope"):
            check_execution_tracking(0., 0., 38.701, self.cfg)

    def test_invalid_measurements_fail_closed(self):
        for values in ((float('nan'), 0., 0.), (0., float('inf'), 0.), (0., 0., -1.)):
            with self.subTest(values=values), self.assertRaises(RuntimeError):
                check_execution_tracking(*values, self.cfg)

    def test_non_h16_retains_its_cartesian_check(self):
        with self.assertRaisesRegex(RuntimeError, "Cartesian path deviation"):
            check_execution_tracking(.001086, .003125, 0., dict(self.cfg, full_h16=False))


if __name__ == '__main__':
    unittest.main()
