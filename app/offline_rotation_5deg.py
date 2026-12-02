"""Saved-log diagnostics only: no GDK imports or robot command publishers."""
import contextlib
import io
import json
from pathlib import Path
import sys

source, run, output = map(Path, sys.argv[1:4])
sys.path.insert(0, str(source))
from g2_continuous_contract import delta, profile, retime, window
import replay_g2_joint_ik_offline as replay
import yaml

output.mkdir(parents=True, exist_ok=False)
cfg = profile(json.loads((source / "continuous_profile.json").read_text()))
# Override only this diagnostic process; never write the live profile.
cfg["max_interpolated_rotation_deg"] = 5.0 / 8
subdivide = "--subdivide" in sys.argv[4:]
if subdivide:
    cfg["max_interpolated_rotation_deg"] = 0.3
    cfg["subdivide_model_rotation"] = True
(output / "candidate_profile.json").write_text(json.dumps(cfg, indent=2))
initial = run / "continuous" / "initial.json"
results, cache = [], {}
last_anchor = json.loads(initial.read_text()) if initial.exists() else None
for cycle in sorted((run / "continuous").glob("cycle_*")):
    request_file = cycle / "request.json"
    if not request_file.exists():
        results.append(dict(cycle=cycle.name, status="NO_SAVED_PREDICTION"))
        continue
    request = json.loads(request_file.read_text())
    anchor_file = cycle / "anchor.json"
    anchor = json.loads(anchor_file.read_text()) if anchor_file.exists() else last_anchor
    record = {"cycle": cycle.name, "model_action_limit_deg": None if subdivide else 5.0,
              "subdivide_model_rotation": subdivide}
    record["saved_workflow_phase"] = (anchor or {}).get("workflow", {}).get("phase")
    record["predicted_release"] = any(row[7] < -0.03 for row in request["targets"])
    job = output / cycle.name
    job.mkdir()
    try:
        if anchor is None:
            raise ValueError("no saved anchor available")
        record["saved_anchor_source_delta"] = delta(anchor["pose"], request["source_pose"])
        # window() itself checks the source against the unmodified saved pose.
        targets = window(anchor, request, cfg)
        points = [anchor["pose"]] + [row[:7] for row in request["targets"]]
        record["max_predicted_action_rotation_deg"] = max(delta(a, b)[1] for a, b in zip(points, points[1:]))
        record["executed_candidate_actions"] = targets["execution_horizon_actions"]
        record["samples_per_action"] = targets.get("samples_per_action", 8)
        record["boundary"] = targets.get("boundary")
        (job / "anchor.json").write_text(json.dumps(anchor))
        (job / "targets.json").write_text(json.dumps(targets))
        with contextlib.redirect_stdout(io.StringIO()):
            replay.main([
                "--solver", str(source / "g2_joint_anchored_trajectory.py"),
                "--anchor", str(job / "anchor.json"),
                "--trajectory", str(job / "targets.json"),
                "--output", str(job / "ik.json"),
                "--urdf", "/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf",
                "--srdf", "/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/G2_t2_crsB_omnipicker.srdf",
                "--package-root", "/home/agi/app/share",
                "--joint-config", "/home/agi/app/bin/motion-control/configuration/robot/G2_t2_crsB/model/right_arm.yaml",
                "--coupled-gripper",
            ], collision_cache=cache)
        ik = json.loads((job / "ik.json").read_text())
        record.update({k: ik[k] for k in ("status", "maximum_position_error_m", "maximum_rotation_error_rad", "joint_path_samples_checked", "violations")})
        if subdivide:
            positions = {j["name"]: j["position"] for j in anchor["joints"]["states"]}
            joint_config = yaml.safe_load(Path("/home/agi/app/bin/motion-control/configuration/robot/G2_t2_crsB/model/right_arm.yaml").read_text())
            record["timing"] = retime(ik["trajectory"]["points"],
                [positions[n] for n in ik["trajectory"]["joint_names"]],
                joint_config, targets["action_count"], cfg)
    except Exception as error:
        record.update(status="REJECTED_OFFLINE", error=str(error))
    results.append(record)
    print(json.dumps(record), flush=True)
    settled = cycle / "settled_anchor.json"
    if settled.exists():
        last_anchor = json.loads(settled.read_text())
report = dict(motor_commands_sent=0, live_profile_modified=False,
              environment_collision_verified=False, joint_dynamics_verified=False,
              model_action_limit_deg=None if subdivide else 5.0,
              subdivide_model_rotation=subdivide, results=results)
(output / "summary.json").write_text(json.dumps(report, indent=2))
