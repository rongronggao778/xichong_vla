#!/usr/bin/env bash
# Run on AGI2. This process only reads sensors and status.
set -eo pipefail
bridge_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source /home/agi/app/env.sh /home/agi/app >/dev/null
exec python3 "$bridge_dir/g2_groot_right_observation_bridge.py" \
  --bind-host 127.0.0.1 --port 19103 \
  --expected-robot-id G2A0104C300331 \
  --gripper-joint-name idx71_gripper_r_inner_joint1 \
  --gripper-feedback-encoding native_radians \
  --include-left-observation \
  --model-input-jpeg-quality 98 \
  --max-camera-skew-ms 50 --max-state-camera-skew-ms 50
