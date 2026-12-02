#!/usr/bin/env python3
"""Replay saved Cartesian targets through the PI0.5 IK, with no GDK import."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time

from g2_groot_pinocchio_collision_check import apply_mimic_feedback, set_named_positions
import numpy as np
import pinocchio as pin
import yaml


def _file_signature(*paths):
    signatures = []
    for path in paths:
        resolved = path.resolve()
        stat = resolved.stat()
        signatures.append(
            (
                str(resolved),
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
            )
        )
    return tuple(signatures)


def _load_runtime(args, runtime_cache):
    """Load immutable planner assets once in one planner process/thread."""
    owner = (os.getpid(), threading.get_ident())
    if runtime_cache and runtime_cache.get("owner") != owner:
        raise RuntimeError("planner runtime cache cannot cross a process or thread")
    key = (
        _file_signature(args.solver, args.urdf, args.srdf, args.joint_config),
        str(Path(args.package_root).resolve()),
        float(args.position_tolerance_m),
        float(args.rotation_tolerance_rad),
    )
    if runtime_cache:
        if runtime_cache.get("key") != key:
            raise RuntimeError("planner static asset changed after warmup")
        cached = runtime_cache["value"]
        if cached.get("mesh_signatures") != _file_signature(*cached.get("mesh_paths", ())):
            raise RuntimeError("planner mesh asset changed after warmup")
        return cached, True
    spec = importlib.util.spec_from_file_location("saved_pi05_ik", args.solver)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    config = yaml.load(
        args.joint_config.read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    )
    joints = {joint["name"]: joint for group in config["joints"] for joint in group}
    limits = np.asarray(
        [
            joints[name].get("position_ik", joints[name]["position"])
            for name in module.RIGHT_ARM_JOINT_NAMES
        ],
        dtype=float,
    )
    if (
        limits.shape != (7, 2)
        or not np.isfinite(limits).all()
        or np.any(limits[:, 0] >= limits[:, 1])
    ):
        raise ValueError("invalid active controller joint limits")
    module.RIGHT_ARM_IK_LOWER = limits[:, 0].copy()
    module.RIGHT_ARM_IK_UPPER = limits[:, 1].copy()
    solver = module.G2RightArmJointAnchoredIK(
        urdf=args.urdf,
        position_tolerance_m=args.position_tolerance_m,
        rotation_tolerance_rad=args.rotation_tolerance_rad,
    )
    model = collision = None
    mesh_paths = ()
    mesh_signatures = ()
    if runtime_cache is not None:
        # The first model discovers every resolved mesh. Capture their identity,
        # then build the model used by the cache while those assets are stable.
        discovered_models = pin.buildModelsFromUrdf(str(args.urdf), args.package_root)
        discovered_collision = discovered_models[1]
        mesh_paths = tuple(
            sorted(
                {
                    Path(geometry.meshPath).resolve()
                    for geometry in discovered_collision.geometryObjects
                    if geometry.meshPath
                    not in ("", "CYLINDER", "BOX", "SPHERE", "CAPSULE", "CONE")
                },
                key=str,
            )
        )
        mesh_signatures = _file_signature(*mesh_paths)
        del discovered_collision, discovered_models
        model, collision, _ = pin.buildModelsFromUrdf(str(args.urdf), args.package_root)
        loaded_mesh_paths = tuple(
            sorted(
                {
                    Path(geometry.meshPath).resolve()
                    for geometry in collision.geometryObjects
                    if geometry.meshPath
                    not in ("", "CYLINDER", "BOX", "SPHERE", "CAPSULE", "CONE")
                },
                key=str,
            )
        )
        if loaded_mesh_paths != mesh_paths:
            raise RuntimeError("planner mesh set changed during warmup")
    hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (
            ("solver", args.solver),
            ("urdf", args.urdf),
            ("srdf", args.srdf),
            ("joint_config", args.joint_config),
        )
    }
    final_key = (
        _file_signature(args.solver, args.urdf, args.srdf, args.joint_config),
        str(Path(args.package_root).resolve()),
        float(args.position_tolerance_m),
        float(args.rotation_tolerance_rad),
    )
    if final_key != key:
        raise RuntimeError("planner static asset changed during warmup")
    if runtime_cache is not None and _file_signature(*mesh_paths) != mesh_signatures:
        raise RuntimeError("planner mesh asset changed during warmup")
    value = dict(
        module=module,
        config=config,
        limits=limits,
        solver=solver,
        model=model,
        collision=collision,
        mesh_paths=mesh_paths,
        mesh_signatures=mesh_signatures,
        hashes=hashes,
    )
    if runtime_cache is not None:
        runtime_cache.clear()
        runtime_cache.update(owner=owner, key=key, value=value)
    return value, False


def main(argv=None, collision_cache=None, runtime_cache=None):
    if collision_cache is not None and runtime_cache is not None:
        raise ValueError("collision_cache and runtime_cache are mutually exclusive")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--anchor", type=Path, required=True)
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, required=True)
    parser.add_argument("--srdf", type=Path, required=True)
    parser.add_argument("--package-root", required=True)
    parser.add_argument("--joint-config", type=Path, required=True)
    parser.add_argument("--position-tolerance-m", type=float, default=1e-4)
    parser.add_argument("--rotation-tolerance-rad", type=float, default=2e-4)
    parser.add_argument("--coupled-gripper", action="store_true")
    args = parser.parse_args(argv)
    total_started = time.monotonic()
    runtime_started = time.monotonic()
    if runtime_cache is None:
        # Keep the standalone/offline behavior unchanged. The live planner
        # opts into the stat-bound cache explicitly after its isolated warmup.
        runtime, runtime_cache_hit = _load_runtime(args, None)
    else:
        runtime, runtime_cache_hit = _load_runtime(args, runtime_cache)
    runtime_load_seconds = time.monotonic() - runtime_started
    module = runtime["module"]
    config = runtime["config"]
    limits = runtime["limits"]
    solver = runtime["solver"]
    anchor = json.loads(args.anchor.read_text())
    targets = np.asarray(json.loads(args.trajectory.read_text())["trajectory"], dtype=float)
    if targets.ndim != 2 or targets.shape[1] != 8 or not np.isfinite(targets).all():
        raise ValueError("expected finite (T,8) saved trajectory")
    positions = {j["name"]: float(j["position"]) for j in anchor["joints"]["states"]}
    for side in ("left", "right"):
        end = anchor["end_state"][side + "_end_state"]
        positions[end["names"][0]] = float(end["end_states"][0]["position"])
    apply_mimic_feedback(args.urdf, positions)
    if args.coupled_gripper and (
        np.any(targets[:, 7] < -0.785 - 1e-6) or np.any(targets[:, 7] > 0.02)
    ):
        raise ValueError("invalid coupled gripper targets")
    if not args.coupled_gripper and not np.allclose(
        targets[:, 7], positions["idx71_gripper_r_inner_joint1"], atol=1e-9, rtol=0
    ):
        raise ValueError("this replay only supports a fixed gripper")
    if not 0 < args.position_tolerance_m <= 1e-4 or not 0 < args.rotation_tolerance_rad <= 2e-4:
        raise ValueError("precision must be positive and no looser than baseline")
    # The reused solver works in the URDF root frame. Verify that its root
    # coincides with base_link instead of assuming this for a different robot.
    q0 = solver.configuration_from_named_state(positions)
    pin.framesForwardKinematics(solver.model, solver.data, q0)
    if not solver.model.existFrame("base_link"):
        raise ValueError("missing base_link")
    base = solver.data.oMf[solver.model.getFrameId("base_link")]
    if np.linalg.norm(base.translation) > 1e-9 or np.linalg.norm(pin.log3(base.rotation)) > 1e-9:
        raise ValueError("solver root differs from base_link; explicit conversion required")
    ik_started = time.monotonic()
    trajectory = solver.solve_pose_sequence(positions, anchor["pose"], targets[:, :7].tolist())
    ik_seconds = time.monotonic() - ik_started
    geometry_started = time.monotonic()
    # Copy the unfiltered model before adding/removing pairs so every proof is
    # isolated. The live cache is invalidated if any static planner asset's
    # filesystem identity changes; checked_plan still verifies content hashes.
    if runtime_cache is not None:
        model = pin.Model(runtime["model"])
        collision = pin.GeometryModel(runtime["collision"])
        cache_hit = runtime_cache_hit
    else:
        cache_key = (
            str(args.urdf.resolve()),
            hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
            str(Path(args.package_root).resolve()),
        )
        cache_hit = collision_cache is not None and cache_key in collision_cache
        if collision_cache is None:
            model, collision, _ = pin.buildModelsFromUrdf(str(args.urdf), args.package_root)
        else:
            if not cache_hit:
                loaded_model, loaded_collision, _ = pin.buildModelsFromUrdf(
                    str(args.urdf), args.package_root
                )
                collision_cache[cache_key] = (loaded_model, loaded_collision)
            cached_model, cached_collision = collision_cache[cache_key]
            model, collision = pin.Model(cached_model), pin.GeometryModel(cached_collision)
    geometry_seconds = time.monotonic() - geometry_started
    collision_proof_started = time.monotonic()
    collision.addAllCollisionPairs()
    pin.removeCollisionPairs(model, collision, str(args.srdf), False)
    data, collision_data = model.createData(), collision.createData()
    q = pin.neutral(model)
    set_named_positions(model, q, positions)
    initial_gripper = positions["idx71_gripper_r_inner_joint1"]
    grip_direction = np.zeros_like(q)
    grip_origin = q.copy()
    if args.coupled_gripper:
        if not model.existJointName("idx71_gripper_r_inner_joint1"):
            raise ValueError("gripper geometry missing")
        changed = dict(positions)
        changed["idx71_gripper_r_inner_joint1"] += 1.0
        apply_mimic_feedback(args.urdf, changed)
        unit_q = q.copy()
        set_named_positions(model, unit_q, changed)
        grip_direction = unit_q - q
    grip_indices = np.flatnonzero(grip_direction)
    previous_gripper = initial_gripper
    indices = [model.joints[model.getJointId(n)].idx_q for n in trajectory.joint_names]
    previous = q[indices].copy()
    violations, checked = [], 0
    endpoint_errors = []
    frame = model.getFrameId("arm_r_end_link")
    for step, point in enumerate(trajectory.points):
        point = np.asarray(point)
        # Check the actual generated joint path, not a second, unrelated IK.
        for fraction in np.linspace(0, 1, 11):
            q[indices] = previous + (point - previous) * fraction
            if args.coupled_gripper:
                value = previous_gripper + (targets[step, 7] - previous_gripper) * fraction
                q[grip_indices] = grip_origin[grip_indices] + grip_direction[grip_indices] * (
                    value - initial_gripper
                )
            checked += 1
            if np.any(q < model.lowerPositionLimit - 1e-9) or np.any(
                q > model.upperPositionLimit + 1e-9
            ):
                violations.append(
                    {"step": step, "fraction": float(fraction), "reason": "urdf_joint_limit"}
                )
            # The native call still evaluates every configured pair. Enumerate
            # pair details only on a hit, avoiding Python crossings on clear paths.
            collided = pin.computeCollisions(model, data, collision, collision_data, q, False)
            pairs = []
            if collided:
                for pair, result in zip(collision.collisionPairs, collision_data.collisionResults):
                    if result.isCollision():
                        pairs.append([
                            collision.geometryObjects[pair.first].name,
                            collision.geometryObjects[pair.second].name,
                        ])
            if pairs:
                violations.append({"step": step, "fraction": float(fraction), "collisions": pairs})
        pin.framesForwardKinematics(model, data, q)
        actual = data.oMf[model.getFrameId("base_link")].inverse() * data.oMf[frame]
        desired = module.pose7_to_se3(targets[step, :7])
        endpoint_errors.append(
            {
                "position_m": float(np.linalg.norm(actual.translation - desired.translation)),
                "rotation_rad": float(
                    np.linalg.norm(pin.log3(desired.rotation @ actual.rotation.T))
                ),
            }
        )
        previous = point.copy()
        previous_gripper = targets[step, 7]
    precision_ok = all(
        e["position_m"] <= 1e-4 and e["rotation_rad"] <= 2e-4 for e in endpoint_errors
    )
    hashes = dict(runtime["hashes"])
    hashes.update(
        anchor=hashlib.sha256(args.anchor.read_bytes()).hexdigest(),
        targets=hashlib.sha256(args.trajectory.read_bytes()).hexdigest(),
    )
    report = {
        "status": "PASS_OFFLINE_ONLY" if precision_ok and not violations else "FAIL",
        "motor_commands_sent": 0,
        "gdk_imported": False,
        "coupled_gripper_checked": args.coupled_gripper,
        "trajectory": trajectory.as_dict(),
        "independent_fk_errors": endpoint_errors,
        "maximum_position_error_m": max(e["position_m"] for e in endpoint_errors),
        "maximum_rotation_error_rad": max(e["rotation_rad"] for e in endpoint_errors),
        "joint_path_samples_checked": checked,
        "collision_pairs": len(collision.collisionPairs),
        "violations": violations,
        "environment_collision_verified": False,
        "joint_dynamics_verified": False,
        "continuous_collision_verified": False,
        "live_execution_validated": False,
        "collision_model_cache_hit": cache_hit,
        "collision_model_seconds": geometry_seconds,
        "planner_runtime_cache_hit": runtime_cache_hit,
        "planner_runtime_load_seconds": runtime_load_seconds,
        "ik_seconds": ik_seconds,
        "collision_proof_seconds": time.monotonic() - collision_proof_started,
        "planner_total_seconds": time.monotonic() - total_started,
        "active_ik_limits": limits.tolist(),
        "hashes": hashes,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("trajectory", "independent_fk_errors", "hashes")
            },
            indent=2,
        )
    )
    if report["status"] != "PASS_OFFLINE_ONLY":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
