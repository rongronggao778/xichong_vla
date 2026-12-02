"""Restore an idle AGI1 soft stop, without trajectory or gripper commands.

Run on .77 after sourcing /home/agi/app/env.sh. Never clears controller faults
or changes collision parameters. A failed post-reset check requests SafeStop.
"""
import json
from pathlib import Path
import time
import uuid

import agibot_gdk as g
from agibot_gdk import dds
import mc_msgs_pb.mc_service_pb2 as m
from genie_msgs_pb.msg.CommonRequest_pb2 import CommonRequest
from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse


def main():
    assert "G2A0104C300331" in Path("/data/version/aid_info.yaml").read_text()
    assert g.gdk_init() == g.GDKRes.kSuccess
    report = dict(status="FAILED", trajectory_commands=0, gripper_commands=0)
    reset_sent = False
    try:
        node = dds.Node("agi1_restore_idle_soft_stop")
        qos, replies = dds.GDKQoS(), {}

        def receive(reply, *_):
            replies[reply.uuid] = reply

        subscriptions = [
            node.create_subscriber("/MotionControlService/SafeStop/response", CommonResponse, qos, receive),
            node.create_subscriber("/MotionControlService/GetCollisionDetectionConfig/response", m.GetCollisionDetectionConfigResponse, qos, receive),
        ]
        stop_pub = node.create_publisher("/MotionControlService/SafeStop/request", CommonRequest, qos)
        config_pub = node.create_publisher("/MotionControlService/GetCollisionDetectionConfig/request", CommonRequest, qos)
        robot = g.Robot()
        time.sleep(1)

        def rpc(pub, data=0):
            request = CommonRequest(uuid=str(uuid.uuid4()), data=data)
            pub.publish(request)
            deadline = time.monotonic() + 4
            while request.uuid not in replies:
                if time.monotonic() > deadline:
                    raise TimeoutError("controller response timeout")
                time.sleep(.01)
            reply = replies.pop(request.uuid)
            assert int(reply.result) == 0, str(reply)
            return reply

        def health(allowed_modes, *, allow_stopped_collision_latch=False):
            state = robot.get_motion_control_status()
            assert int(state.mode) in allowed_modes and int(state.control_mode) == 1
            assert int(state.error_code) == 0
            error_msg = str(state.error_msg).strip()
            if error_msg:
                assert (
                    allow_stopped_collision_latch
                    and int(state.mode) == 0
                    and error_msg == "Collision detected"
                ), error_msg
            assert not list(state.collision_pairs_1) and not list(state.collision_pairs_2)
            joints = robot.get_joint_states()
            assert all(int(j["error_code"]) == 0 for j in joints["states"])
            assert max(abs(j["velocity"]) for j in joints["states"]) < .01
            return state, joints

        before_config = rpc(config_pub).config
        assert before_config.is_enable, "collision protection must already be enabled"
        state, initial = health((0, 1), allow_stopped_collision_latch=True)
        report["mode_before"] = int(state.mode)
        start = {j["name"]: j["position"] for j in initial["states"]}
        if int(state.mode) == 0:
            reset_sent = True
            reply = rpc(stop_pub, 1)
            report["reset_reply"] = dict(result=int(reply.result), reason=str(reply.reason))
        time.sleep(.3)
        previous = int(initial["timestamp"])
        max_drift = 0.
        for _ in range(100):
            state, joints = health((1,))
            assert int(joints["timestamp"]) > previous, "joint feedback did not advance"
            previous = int(joints["timestamp"])
            drift = max(abs(j["position"] - start[j["name"]]) for j in joints["states"])
            max_drift = max(max_drift, drift)
            assert drift < .001, "joints moved during reset"
            time.sleep(.1)
        after_config = rpc(config_pub).config
        assert before_config == after_config, "collision configuration changed"
        report.update(status="PASS_STATIC_10_SECONDS", mode=int(state.mode), control_mode=int(state.control_mode), error_code=int(state.error_code), max_joint_drift_rad=max_drift, collision_enabled=bool(after_config.is_enable), dynamic_threshold=bool(after_config.enable_dynamic_threshold))
    except BaseException as error:
        report["error"] = repr(error)
        if reset_sent:
            try:
                rpc(stop_pub, 0)
                report["failure_stop_requested"] = True
            except Exception as stop_error:
                report["failure_stop_error"] = repr(stop_error)
        raise
    finally:
        Path("/tmp/agi1_restore_after_soft_stop.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        g.gdk_release()


if __name__ == "__main__":
    main()
