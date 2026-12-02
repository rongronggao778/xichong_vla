#!/usr/bin/env bash
set -Eeuo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../local_env.sh"
exec "$HERE/runtime/.venv/bin/python" \
  "$HERE/agi1_xichong_mqtt_worker.py" --broker 10.42.1.101 "$@"
