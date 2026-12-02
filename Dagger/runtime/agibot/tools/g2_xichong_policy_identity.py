"""Checkpoint identity checks for the isolated AGI1 policy server."""

import hashlib
import json
from pathlib import Path


def checkpoint_identity(model_path: str | Path) -> dict:
    """Identify the selected checkpoint without reading gigabytes of weights."""
    root = Path(model_path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"checkpoint is not a directory: {root}")
    metadata = {}
    for name in (
        "config.json", "processor_config.json", "statistics.json",
        "embodiment_id.json", "model.safetensors.index.json",
        "data_contract.json", "task_description.txt", "g2_mbu_modality.py",
    ):
        path = root / name
        if path.is_file():
            metadata[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    weights = {}
    for path in sorted({*root.glob("*.safetensors"), *root.glob("pytorch_model*.bin")}):
        stat = path.stat()
        weights[path.name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    payload = json.dumps({"metadata": metadata, "weights": weights}, sort_keys=True)
    return {
        "schema": 1,
        "model_path": str(root),
        "checkpoint_fingerprint": hashlib.sha256(payload.encode()).hexdigest(),
    }


def validate_resident_policy(policy, model_path: str | Path) -> dict:
    """Reject an older or unidentifiable process on the configured policy port."""
    expected = checkpoint_identity(model_path)
    try:
        actual = policy.call_endpoint("get_checkpoint_identity", requires_input=False)
    except Exception as error:
        raise RuntimeError(
            "resident policy has no verifiable checkpoint identity; restart the AGI1 worker"
        ) from error
    if actual != expected:
        actual_path = actual.get("model_path") if isinstance(actual, dict) else actual
        raise RuntimeError(
            f"resident policy checkpoint mismatch: expected {expected['model_path']}, "
            f"loaded {actual_path}; restart the AGI1 worker"
        )
    return actual
