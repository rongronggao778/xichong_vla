#!/usr/bin/env bash
set -Eeuo pipefail
DAGGER_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$DAGGER_DIR/runtime:$DAGGER_DIR"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 GR00T_BACKBONE_INIT_FROM_CONFIG=1
export PYTHONPYCACHEPREFIX="$DAGGER_DIR/cache/pycache"
export XDG_CACHE_HOME="$DAGGER_DIR/cache" HF_HOME="$DAGGER_DIR/cache/huggingface"
export TORCH_HOME="$DAGGER_DIR/cache/torch" TRITON_CACHE_DIR="$DAGGER_DIR/cache/triton"
case "${1:---check-only}" in
  --check-only) exec "$DAGGER_DIR/runtime/.venv/bin/python" "$DAGGER_DIR/agi1_xichong_mqtt_worker.py" --check-only ;;
  --enable-vr-takeover-test) exec "$DAGGER_DIR/runtime/.venv/bin/python" "$DAGGER_DIR/agi1_xichong_mqtt_worker.py" --broker 10.42.1.101 ;;
  *) echo 'Use --check-only or --enable-vr-takeover-test' >&2; exit 2 ;;
esac
