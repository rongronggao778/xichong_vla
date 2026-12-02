"""Read-only joint interpolation check, preserving the selected gripper state."""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import agibot_gdk as g
import numpy as np
import pinocchio as pin
import yaml

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--release", required=True)
parser.add_argument("--gripper-state", choices=("open", "held"), default="open")
args = parser.parse_args()
root = Path(args.root)
sys.path.insert(0, args.release)
from g2_groot_pinocchio_collision_check import apply_mimic_feedback, set_named_positions
from g2_ptp_clock import PTPClock

ref = json.loads((root / "reference.json").read_text())
assert ref["robot_id"] == "G2A0104C300331"
assert ref["robot_id"] in Path("/data/version/aid_info.yaml").read_text()
clock = PTPClock()
assert g.gdk_init() == g.GDKRes.kSuccess
try:
    robot = g.Robot()
    time.sleep(1)
    status = robot.get_motion_control_status()
    assert (int(status.mode), int(status.control_mode), int(status.error_code)) == (1, 1, 0)
    assert not str(status.error_msg) and not list(status.collision_pairs_1) and not list(status.collision_pairs_2)
    cfg = robot.get_collision_detection_config()
    assert cfg.is_enabled and int(cfg.sensitivity) == 3
    state = robot.get_joint_states()
    assert 0 <= (clock.now_ns() - int(state["timestamp"])) / 1e9 < .1
    assert all(int(j["error_code"]) == 0 and abs(j["velocity"]) < .01 for j in state["states"])
    initial = {j["name"]: float(j["position"]) for j in state["states"]}
    positions = dict(initial)
    ends = robot.get_end_state()
    for side in ("left", "right"):
        end = ends[side + "_end_state"]
        for name, item in zip(end["names"], end["end_states"]):
            assert int(item["err_code"]) == 0
            positions[name] = float(item["position"])
    grip = positions["idx71_gripper_r_inner_joint1"]
    assert (-.805 <= grip <= -.70) if args.gripper_state == "open" else (-.08 <= grip <= .02)
finally:
    g.gdk_release()
    clock.close()

target = {name: ref["target_joints"][name] if name.startswith("idx6") else value
          for name, value in initial.items()}
assert max(abs(initial[n]-v) for n,v in ref["target_joints"].items() if not n.startswith("idx6")) < .005
urdf = Path("/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf")
apply_mimic_feedback(urdf, positions)
model, geom, _ = pin.buildModelsFromUrdf(str(urdf), "/home/agi/app/share")
geom.addAllCollisionPairs()
pin.removeCollisionPairs(model, geom, "/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/G2_t2_crsB_omnipicker.srdf", False)
data, gd = model.createData(), geom.createData()
q0 = pin.neutral(model)
set_named_positions(model, q0, positions)
q1 = q0.copy()
set_named_positions(model, q1, target)
configuration = yaml.safe_load(Path("/home/agi/app/bin/motion-control/configuration/robot/G2_t2_crsB/model/right_arm.yaml").read_text())
violations, collisions, xyz = [], [], []
for group in configuration["joints"]:
    for item in group:
        lo, hi = item.get("position_ik", item["position"])
        for tag, value in (("initial", initial[item["name"]]), ("target", target[item["name"]])):
            if not lo <= value <= hi:
                violations.append(dict(joint=item["name"], point=tag, value=value))
maximum = max(abs(target[n]-v) for n,v in initial.items())
samples = max(201, math.ceil(maximum/.001)+1)
for fraction in np.linspace(0, 1, samples):
    q = pin.interpolate(model, q0, q1, fraction)
    if np.any(q < model.lowerPositionLimit-1e-9) or np.any(q > model.upperPositionLimit+1e-9):
        violations.append(dict(fraction=float(fraction), kind="urdf"))
        break
    pin.computeCollisions(model, data, geom, gd, q, False)
    hits = []
    for i, result in enumerate(gd.collisionResults):
        if result.isCollision():
            pair = geom.collisionPairs[i]
            hits.append([geom.geometryObjects[pair.first].name,geom.geometryObjects[pair.second].name])
    if hits:
        collisions.append(dict(fraction=float(fraction), pairs=hits))
        break
    pin.framesForwardKinematics(model, data, q)
    base = data.oMf[model.getFrameId("base_link")]
    end = data.oMf[model.getFrameId("arm_r_end_link")]
    xyz.append((base.inverse()*end).translation.tolist())
plan = dict(robot_id=ref["robot_id"], start_joint_positions=initial, target_joints=target,
            self_collisions=collisions, joint_limit_violations=violations,
            segments=math.ceil(maximum/.04), samples=samples,
            right_gripper_hold_position=positions["idx71_gripper_r_inner_joint1"],
            gripper_state=args.gripper_state,
            right_eef_xyz_path_bounds=[np.min(xyz,axis=0).tolist(),np.max(xyz,axis=0).tolist()] if xyz else None,
            environment_geometry_checked=False, motion_commands=0)
(root/"plan.json").write_text(json.dumps(plan,indent=2)+"\n")
print(json.dumps(plan),flush=True)
assert not collisions and not violations, "return path validation failed"
