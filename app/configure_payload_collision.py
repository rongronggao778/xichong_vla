"""Keep native collision protection enabled and select the payload-safe static threshold."""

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
    report = {"status": "FAILED", "trajectory_commands": 0, "gripper_commands": 0}
    try:
        node = dds.Node("agi1_payload_collision_config")
        qos, replies = dds.GDKQoS(), {}

        def receive(reply, *_):
            replies[reply.uuid] = reply

        subscriptions = [
            node.create_subscriber(
                "/MotionControlService/GetCollisionDetectionConfig/response",
                m.GetCollisionDetectionConfigResponse,
                qos,
                receive,
            ),
            node.create_subscriber(
                "/MotionControlService/SetCollisionDetectionConfig/response",
                CommonResponse,
                qos,
                receive,
            ),
        ]
        get_pub = node.create_publisher(
            "/MotionControlService/GetCollisionDetectionConfig/request", CommonRequest, qos
        )
        set_pub = node.create_publisher(
            "/MotionControlService/SetCollisionDetectionConfig/request",
            m.SetCollisionDetectionConfigRequest,
            qos,
        )
        time.sleep(0.5)

        def rpc(pub, request):
            request.uuid = str(uuid.uuid4())
            pub.publish(request)
            deadline = time.monotonic() + 4
            while request.uuid not in replies:
                if time.monotonic() > deadline:
                    raise TimeoutError("collision service response timeout")
                time.sleep(0.01)
            reply = replies.pop(request.uuid)
            if int(reply.result) != 0:
                raise RuntimeError(str(reply))
            return reply

        def fields(config):
            return {
                key: getattr(config, key)
                for key in (
                    "is_enable",
                    "sensitivity",
                    "enable_dynamic_threshold",
                    "checkout_time_out_ms",
                )
            }

        before = rpc(get_pub, CommonRequest()).config
        report["before"] = fields(before)
        request = m.SetCollisionDetectionConfigRequest()
        request.config.CopyFrom(before)
        request.config.is_enable = True
        request.config.sensitivity = 3
        request.config.enable_dynamic_threshold = False
        rpc(set_pub, request)

        after = rpc(get_pub, CommonRequest()).config
        report["after"] = fields(after)
        assert report["after"] == dict(
            report["before"],
            is_enable=True,
            sensitivity=3,
            enable_dynamic_threshold=False,
        )
        report["status"] = "PASS_COLLISION_ENABLED_PAYLOAD_STATIC_THRESHOLD"
    finally:
        print(json.dumps(report), flush=True)
        g.gdk_release()


if __name__ == "__main__":
    main()
