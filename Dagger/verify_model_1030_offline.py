#!/usr/bin/env python3
"""Verify a local policy using recorded training inputs; never connect to a robot."""

import argparse
import json
from pathlib import Path
import sys
import time


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "runtime"))
DEFAULT_EPISODE = HERE.parent / "recorded_inputs/episode_000000"


def recorded_observation(episode: Path, frame: int):
    """Read the same raw state and JPEG files used by the dataset converter."""
    import cv2
    import numpy as np
    from agibot.tools.g2_xichong_policy_contract_1030 import TASK_PROMPT, source_pose

    with np.load(episode / "arrays.npz", allow_pickle=False) as arrays:
        states = np.asarray(arrays["states"], dtype=np.float64)
        if states.ndim != 2 or states.shape[1] != 16:
            raise ValueError(f"recorded state shape mismatch: {states.shape}")
        if not 0 <= frame < len(states):
            raise ValueError(f"frame {frame} is outside recorded episode of {len(states)} frames")
        state = states[frame].copy()
    pose = source_pose(state[8:15])
    gripper = float(state[15])
    if not np.isfinite(gripper) or not -0.785001 <= gripper <= 0.000001:
        raise ValueError(f"recorded gripper value outside training range: {gripper}")
    videos = {}
    image_paths = {}
    for camera in ("head_color", "hand_left", "hand_right"):
        path = episode / "images" / f"{camera}_{frame:06d}.jpg"
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"cannot read recorded image: {path}")
        if bgr.shape != (480, 640, 3) or bgr.dtype != np.uint8:
            raise ValueError(f"recorded {camera} image format mismatch: {bgr.shape}, {bgr.dtype}")
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        videos[camera] = rgb[None, None, ...]
        image_paths[camera] = str(path.resolve())
    observation = {
        "video": videos,
        "state": {
            "left_pose": source_pose(state[:7]).astype(np.float32)[None, None, ...],
            "left_gripper": np.asarray([[[state[7]]]], dtype=np.float32),
            "right_pose": pose.astype(np.float32)[None, None, ...],
            "right_gripper": np.asarray([[[gripper]]], dtype=np.float32),
        },
        "language": {"annotation.human.task_description": [[TASK_PROMPT]]},
    }
    details = {
        "kind": "recorded_training_episode",
        "episode": str(episode.resolve()),
        "frame_index": frame,
        "images": image_paths,
        "source_pose_xyz_xyzw": pose.tolist(),
        "right_gripper_radians": gripper,
        "task_prompt": TASK_PROMPT,
        "observation_shapes": {
            group: {key: list(value.shape) for key, value in observation[group].items()}
            for group in ("video", "state")
        },
    }
    return observation, pose, details


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--policy-port", type=int, default=15567)
    parser.add_argument("--dataset-episode", type=Path, default=DEFAULT_EPISODE)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--calls", type=int, choices=(1, 2), default=2)
    parser.add_argument("--timeout-ms", type=int, default=60000)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    if not 1024 <= args.policy_port <= 65535 or args.timeout_ms <= 0:
        parser.error("policy port or timeout is invalid")
    report = {
        "status": "FAIL_OFFLINE_INFERENCE",
        "scope": "local_policy_inference_on_recorded_training_inputs",
        "robot_connections_opened": 0,
        "motor_commands_sent": 0,
        "mqtt_connections_opened": 0,
        "motion_verified": False,
        "policy_host": "127.0.0.1",
        "policy_port": args.policy_port,
        "calls": [],
    }
    try:
        import numpy as np
        from gr00t.policy.server_client import PolicyClient
        from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract, plain
        from agibot.tools.g2_xichong_policy_identity import validate_resident_policy

        model_path = args.model_path
        if model_path is None:
            model_path = Path(json.loads((HERE / "config.json").read_text())["model_path"])
        contract = XichongPolicyContract()
        report["checkpoint"] = contract.validate_checkpoint(model_path)
        observation, pose, sample = recorded_observation(args.dataset_episode, args.frame_index)
        report["input"] = sample
        with PolicyClient("127.0.0.1", args.policy_port, timeout_ms=args.timeout_ms) as policy:
            if not policy.ping():
                raise RuntimeError("local policy server ping failed")
            report["checkpoint_identity"] = validate_resident_policy(policy, model_path)
            modality = policy.get_modality_config()
            contract.validate_modality(modality)
            report["modality"] = plain(modality)
            for index in range(args.calls):
                started = time.monotonic()
                action, policy_info = policy.get_action(observation)
                inference_ms = (time.monotonic() - started) * 1000
                started = time.monotonic()
                targets = contract.decode(action, pose)
                decode_ms = (time.monotonic() - started) * 1000
                if targets.shape != (contract.horizon, 8) or not np.isfinite(targets).all():
                    raise ValueError("decoded target shape/value mismatch")
                quaternion_norms = np.linalg.norm(targets[:, 3:7], axis=1)
                if not np.allclose(quaternion_norms, 1.0, rtol=0, atol=1e-6):
                    raise ValueError("decoded target quaternions are not unit length")
                raw_ee = np.asarray(action["right_delta"], dtype=np.float64)[0]
                raw_gripper = np.asarray(action["right_gripper"], dtype=np.float64)[0, :, 0]
                report["calls"].append({
                    "index": index,
                    "inference_ms": inference_ms,
                    "decode_ms": decode_ms,
                    "raw_action_shapes": {key: list(np.asarray(value).shape) for key, value in action.items()},
                    "target_shape": list(targets.shape),
                    "all_finite": True,
                    "maximum_quaternion_norm_error": float(np.max(np.abs(quaternion_norms - 1))),
                    "maximum_per_frame_translation_mm": float(np.max(np.linalg.norm(raw_ee[:, :3], axis=1)) * 1000),
                    "maximum_per_frame_rotation_degrees": float(np.degrees(np.max(np.linalg.norm(raw_ee[:, 3:], axis=1)))),
                    "raw_gripper_radians_range": [float(raw_gripper.min()), float(raw_gripper.max())],
                    "raw_gripper_in_demonstrated_range": bool(np.all((-0.785001 <= raw_gripper) & (raw_gripper <= 0.000001))),
                    "raw_action": plain(action),
                    "targets_xyz_xyzw_gripper": targets.tolist(),
                    "policy_info": plain(policy_info),
                })
            validate_resident_policy(policy, model_path)
        report["status"] = "PASS_OFFLINE_INFERENCE"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    encoded = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded)
    print(encoded, end="")
    return 0 if report["status"] == "PASS_OFFLINE_INFERENCE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
