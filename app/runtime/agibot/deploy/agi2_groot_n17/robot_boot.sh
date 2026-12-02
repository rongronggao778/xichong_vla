#!/usr/bin/env bash
# Preserve the complete GDK environment; never overwrite PYTHONPATH.
set -eo pipefail
runtime_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime_args=("$@")
set --
source /home/agi/app/env.sh /home/agi/app >/dev/null
exec python3 -u "$runtime_dir/robot_runtime.py" "${runtime_args[@]}"
