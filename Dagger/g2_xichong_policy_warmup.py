"""Warm the isolated loopback policy using recorded inputs; never execute actions."""

from contextlib import nullcontext
import math
from pathlib import Path
import time


EXPECTED_MODEL_PATH = "/home/minth/xichong_agi1_model_1030_local/models/model_1030"
WARMUP_CALLS = 2


def _validated_targets(targets, horizon):
    """Validate decoded targets using stdlib so CPU fake tests need no NumPy."""
    if tuple(targets.shape) != (horizon, 8):
        raise ValueError("warmup decoded target shape mismatch")
    rows = targets.tolist()
    if len(rows) != horizon or any(len(row) != 8 for row in rows):
        raise ValueError("warmup decoded target rows mismatch")
    maximum_norm_error = 0.0
    for row in rows:
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in row):
            raise ValueError("warmup decoded targets contain non-finite values")
        error = abs(math.sqrt(sum(value * value for value in row[3:7])) - 1.0)
        if error > 1e-6:
            raise ValueError("warmup decoded quaternion is not unit length")
        maximum_norm_error = max(maximum_norm_error, error)
    return maximum_norm_error


def warm_resident_policy(
    config, policy=None, *, policy_factory=None, observation_loader=None,
    contract=None, identity_validator=None,
):
    """Run exactly two offline predictions before READY; raise on any failure.

    A supplied policy remains owned by the caller. Otherwise a temporary client
    connects only to 127.0.0.1 and is closed on success or error. Injection hooks
    are for offline tests; normal operation uses the existing model contract,
    identity validator, and recorded training episode/frame 0 loader.
    """
    if config.get("model_path") != EXPECTED_MODEL_PATH:
        raise ValueError("warmup requires the model_1030 model path")
    port = config.get("policy_port")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("invalid loopback policy warmup port")
    timeout_ms = config.get("policy_warmup_timeout_ms", 60000)
    if type(timeout_ms) is not int or not 0 < timeout_ms <= 120000:
        raise ValueError("policy warmup timeout must be in 1..120000 ms")
    if contract is None:
        from agibot.tools.g2_xichong_policy_contract_1030 import XichongPolicyContract
        contract = XichongPolicyContract()
    if identity_validator is None:
        from agibot.tools.g2_xichong_policy_identity import validate_resident_policy
        identity_validator = validate_resident_policy
    if observation_loader is None:
        from verify_model_1030_offline import DEFAULT_EPISODE, recorded_observation
        observation_loader = lambda: recorded_observation(DEFAULT_EPISODE, 0)
    if policy is None and policy_factory is None:
        from gr00t.policy.server_client import PolicyClient
        policy_factory = PolicyClient

    started = time.monotonic()
    checkpoint = contract.validate_checkpoint(Path(config["model_path"]))
    observation, pose, sample = observation_loader()
    if not isinstance(sample, dict) or sample.get("kind") != "recorded_training_episode" or sample.get("frame_index") != 0:
        raise ValueError("warmup requires recorded training episode frame 0")
    inputs_ready = time.monotonic()
    report = dict(
        status="PASS_RECORDED_POLICY_WARMUP", scope="loopback_policy_recorded_training_inputs_only",
        policy_host="127.0.0.1", policy_port=port, checkpoint=checkpoint, input=sample,
        robot_connections_opened=0, mqtt_connections_opened=0, motor_commands_sent=0,
        action_submissions=0, calls=[], input_load_ms=(inputs_ready - started) * 1000,
    )
    context = nullcontext(policy) if policy is not None else policy_factory(
        "127.0.0.1", port, timeout_ms=timeout_ms
    )
    with context as active_policy:
        if not active_policy.ping():
            raise RuntimeError("loopback policy ping failed during warmup")
        identity = identity_validator(active_policy, config["model_path"])
        contract.validate_modality(active_policy.get_modality_config())
        for index in range(WARMUP_CALLS):
            call_started = time.monotonic()
            action, _policy_info = active_policy.get_action(observation)
            inference_finished = time.monotonic()
            targets = contract.decode(action, pose)
            norm_error = _validated_targets(targets, contract.horizon)
            report["calls"].append(dict(
                index=index, inference_ms=(inference_finished - call_started) * 1000,
                decode_and_validation_ms=(time.monotonic() - inference_finished) * 1000,
                target_shape=list(targets.shape), all_finite=True,
                maximum_quaternion_norm_error=norm_error,
            ))
        final_identity = identity_validator(active_policy, config["model_path"])
        if final_identity != identity:
            raise RuntimeError("policy checkpoint identity changed during warmup")
        report["checkpoint_identity"] = final_identity
    report["elapsed_ms"] = (time.monotonic() - started) * 1000
    return report
