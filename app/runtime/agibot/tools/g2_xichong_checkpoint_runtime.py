"""Build an isolated local-backbone view without modifying checkpoint files."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from agibot.tools.g2_xichong_policy_identity import checkpoint_identity


MANIFEST_NAME = "runtime_checkpoint_manifest.json"


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def _resolve_backbone(model_name: str) -> Path:
    local_path = Path(model_name)
    if local_path.is_dir():
        return local_path.resolve(strict=True)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=model_name, local_files_only=True)).resolve(strict=True)


def _validate_overlay(root: Path, derived: dict[str, bytes], links: dict[str, Path]) -> None:
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"runtime checkpoint is not a regular directory: {root}")
    if {path.name for path in root.iterdir()} != set(derived) | set(links):
        raise RuntimeError(f"runtime checkpoint file set changed: {root}")
    for name, data in derived.items():
        path = root / name
        if path.is_symlink() or not path.is_file() or path.read_bytes() != data:
            raise RuntimeError(f"runtime checkpoint metadata changed: {path}")
    for name, source in links.items():
        path = root / name
        if not path.is_symlink() or os.readlink(path) != str(source) or not path.exists():
            raise RuntimeError(f"runtime checkpoint source link changed: {path}")


def prepare_runtime_checkpoint(
    model_path: str | Path,
    runtime_root: str | Path,
    *,
    backbone_path: str | Path | None = None,
    use_flash_attention: bool | None = None,
) -> Path:
    """Return a content-addressed checkpoint view using a cached local backbone.

    By default only model_name changes in two copied metadata files. An optional
    attention backend override changes use_flash_attention in the derived model
    config only. All other entries, including weights and statistics, link to the source.
    An exclusive lock and atomic rename prevent readers seeing partial views.
    """
    source_identity = checkpoint_identity(model_path)
    source = Path(source_identity["model_path"])
    config = json.loads((source / "config.json").read_text())
    processor = json.loads((source / "processor_config.json").read_text())
    model_name = config["model_name"]
    if processor["processor_kwargs"]["model_name"] != model_name:
        raise ValueError("checkpoint model and processor backbone names differ")
    backbone = (
        Path(backbone_path).resolve(strict=True)
        if backbone_path is not None
        else _resolve_backbone(model_name)
    )
    if not backbone.is_dir():
        raise ValueError(f"backbone snapshot is not a directory: {backbone}")
    if use_flash_attention is not None:
        config["use_flash_attention"] = bool(use_flash_attention)
    config["model_name"] = str(backbone)
    processor["processor_kwargs"]["model_name"] = str(backbone)
    derived = {
        "config.json": _json_bytes(config),
        "processor_config.json": _json_bytes(processor),
    }
    entries = {path.name: path for path in source.iterdir()}
    if MANIFEST_NAME in entries:
        raise ValueError("source checkpoint contains a reserved runtime manifest name")
    links = {name: path for name, path in entries.items() if name not in derived}
    manifest = {
        "schema": 1,
        "source_identity": source_identity,
        "backbone_snapshot": str(backbone),
        "derived_file_sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in derived.items()
        },
        "source_links": {name: str(path) for name, path in links.items()},
    }
    fingerprint = hashlib.sha256(_json_bytes(manifest)).hexdigest()
    manifest["runtime_fingerprint"] = fingerprint
    derived[MANIFEST_NAME] = _json_bytes(manifest)
    runtime_root = Path(runtime_root).resolve()
    runtime_root.mkdir(parents=True, exist_ok=True)
    target = runtime_root / fingerprint
    with (runtime_root / f".{fingerprint}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists() or target.is_symlink():
            _validate_overlay(target, derived, links)
        else:
            temporary = Path(tempfile.mkdtemp(prefix=f".{fingerprint}.tmp-", dir=runtime_root))
            try:
                for name, data in derived.items():
                    (temporary / name).write_bytes(data)
                for name, path in links.items():
                    (temporary / name).symlink_to(path, target_is_directory=path.is_dir())
                _validate_overlay(temporary, derived, links)
                temporary.rename(target)
            finally:
                if temporary.exists():
                    shutil.rmtree(temporary)
        if checkpoint_identity(source) != source_identity:
            raise RuntimeError("source checkpoint changed while preparing runtime view")
    return target
