#!/usr/bin/env bash
set -Eeuo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "$HERE/runtime/.venv/bin/python" "$HERE/run_agi1_inference_h8x2.py" "$@"
