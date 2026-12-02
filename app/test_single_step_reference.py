"""No-motion tests for the saved AGI1 initial-pose boundary."""
import json
from pathlib import Path
import unittest

import run_agi1_inference
from agibot.tools.g2_single_step_contract import require_initial_reference


class InitialPoseTests(unittest.TestCase):
    def setUp(self):
        self.reference = json.loads((Path(__file__).parent / 'reference_poses/xichong_agi1_initial_pose.json').read_text())
        self.anchor = dict(aid=self.reference['robot_id'], pose=self.reference['target_right_pose_xyzw'].copy(), joints=dict(states=[dict(name=n, position=v) for n,v in self.reference['target_joints'].items()]))

    def test_saved_robot_pose_accepted(self):
        require_initial_reference(self.anchor, self.reference)

    def test_wrong_robot_rejected(self):
        self.anchor['aid'] = 'wrong_robot'
        with self.assertRaises(ValueError):
            require_initial_reference(self.anchor, self.reference)

    def test_left_arm_shift_rejected(self):
        next(j for j in self.anchor['joints']['states'] if j['name']=='idx21_arm_l_joint1')['position'] += .006
        with self.assertRaises(ValueError):
            require_initial_reference(self.anchor, self.reference)

    def test_cartesian_shift_rejected(self):
        self.anchor['pose'][0] += .003
        with self.assertRaises(ValueError):
            require_initial_reference(self.anchor, self.reference)

    def test_missing_joint_rejected(self):
        self.anchor['joints']['states'].pop()
        with self.assertRaises(ValueError):
            require_initial_reference(self.anchor, self.reference)

    def test_nonfinite_reference_rejected(self):
        self.reference['target_joints']['idx21_arm_l_joint1'] = float('nan')
        with self.assertRaises(ValueError):
            require_initial_reference(self.anchor, self.reference)
