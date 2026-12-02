#!/usr/bin/env bash
set -Eeuo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
"$HERE/runtime/.venv/bin/python" "$HERE/cleanup_agi1_xichong_services.py"
exec bash "$HERE/run_agi1_xichong_mqtt_worker.sh" "$@"
