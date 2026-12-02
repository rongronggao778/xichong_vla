#!/usr/bin/env bash
# Source this file before local inference or offline verification.
XICHONG_LOCAL_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export XICHONG_LOCAL_ROOT
export VIRTUAL_ENV="$XICHONG_LOCAL_ROOT/.venv"
case "$PATH" in
  "$VIRTUAL_ENV/bin"|"$VIRTUAL_ENV/bin":*) ;;
  *) export PATH="$VIRTUAL_ENV/bin:$PATH" ;;
esac
export HF_HOME="$XICHONG_LOCAL_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export XDG_CACHE_HOME="$XICHONG_LOCAL_ROOT/cache"
export TORCH_HOME="$XICHONG_LOCAL_ROOT/cache/torch"
export TORCH_EXTENSIONS_DIR="$XICHONG_LOCAL_ROOT/cache/torch_extensions"
export TRITON_CACHE_DIR="$XICHONG_LOCAL_ROOT/cache/triton"
export CUDA_CACHE_PATH="$XICHONG_LOCAL_ROOT/cache/cuda"
export MPLCONFIGDIR="$XICHONG_LOCAL_ROOT/cache/matplotlib"
export PYTHONPYCACHEPREFIX="$XICHONG_LOCAL_ROOT/cache/pycache"
export PYTHONNOUSERSITE=1
export PYTHONPATH="$XICHONG_LOCAL_ROOT/source:$XICHONG_LOCAL_ROOT/app/runtime"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1
export GR00T_BACKBONE_INIT_FROM_CONFIG=1
mkdir -p "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$TORCH_HOME" \
  "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" \
  "$MPLCONFIGDIR" "$PYTHONPYCACHEPREFIX"
