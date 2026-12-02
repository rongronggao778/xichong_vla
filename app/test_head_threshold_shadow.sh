#!/usr/bin/env bash
# Compare a 1.5% head-image veto using live observations and model, without motion.
set -euo pipefail
task_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec /home/huang/grr/Isaac-GR00T/.venv/bin/python \
  "$task_dir/runtime/agibot/scripts/run_agi2_groot.py" \
  --config "$task_dir/config.json" \
  --continuous-profile "$task_dir/profile_head_trial.json" \
  --mode continuous-shadow --cycles 3
