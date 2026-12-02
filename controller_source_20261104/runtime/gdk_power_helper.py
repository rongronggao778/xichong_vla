#!/usr/bin/env python3
"""只读 GDK 底盘电源状态, 输出 JSON 到 stdout。需在 source /home/agi/app/env.sh 后运行。"""
import json
import sys
import time

sys.path.insert(0, "/home/agi/app/gdk/lib")

import agibot_gdk

robot = agibot_gdk.Robot()
time.sleep(1.5)
ps = robot.get_chassis_power_state()

batteries = list(getattr(ps, "battery_states", []) or [])
out = {
    "battery_soc": [float(b.battery_soc) for b in batteries],
    "battery_voltage": [float(b.battery_output_voltage) for b in batteries],
    "charge_plug_insert": int(ps.charge_plug_insert_state),
    "estop": int(ps.emergency_stop_pedal_state),
    "estop_fault": int(ps.emergency_stop_pedal_fault_state),
    "board_fault": int(ps.chassis_power_board_fault_state),
    "board_temp": float(ps.chassis_power_board_temperature),
    "motor_power": [
        int(ps.chassis_left_traction_motor_power_state),
        int(ps.chassis_right_traction_motor_power_state),
        int(ps.chassis_left_steering_motor_power_state),
        int(ps.chassis_right_steering_motor_power_state),
    ],
}
print(json.dumps(out, ensure_ascii=False))
