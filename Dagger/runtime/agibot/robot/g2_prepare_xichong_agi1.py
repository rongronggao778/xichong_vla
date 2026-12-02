#!/usr/bin/env python3
"""Controller checks shared by standalone CLI and the prewarmed executor.

The executor owns GDK and Robot. ControllerPreflight only prepares its DDS
request/reply channel, and reads fresh state when check() is called at START.
"""
import argparse
import json
from pathlib import Path
import threading
import time
import uuid

ROBOT_ID = "G2A0104C300331"
RUNTIME_VARIANT = "dagger_agi1_20261201"

def collision_fields(config):
    return {
        "is_enable": bool(config.is_enable),
        "sensitivity": int(config.sensitivity),
        "enable_dynamic_threshold": bool(config.enable_dynamic_threshold),
        "checkout_time_out_ms": int(config.checkout_time_out_ms),
    }


def check_controller(robot, rpc, get_collision, set_collision, safe_stop,
                     CommonRequest, SetCollisionDetectionRequest,
                     *, phase="prepare", native_collision="enabled", report=None):
    """Original phase semantics; dependencies are explicit for offline testing."""
    if phase not in ("full", "prepare", "start"):
        raise ValueError("unknown controller check phase")
    report = report if report is not None else {}
    report.update(status="FAILED_PREFLIGHT", robot_id=ROBOT_ID,
                  trajectory_commands=0, gripper_commands=0, phase=phase)
    before = rpc(get_collision, CommonRequest()).config
    report["collision_before"] = collision_fields(before)

    # MQTT PREPARE may run while the robot is carrying a workpiece, so it
    # remains configuration-neutral. Force-sensor calibration can alter
    # collision settings, so a direct/full launch applies the selected
    # profile's explicit policy before inference.
    if phase == "prepare":
        desired = dict(report["collision_before"])
        report["collision_configuration_restored"] = False
        report["collision_configuration_preserved"] = True
    else:
        desired = dict(
            report["collision_before"],
            is_enable=native_collision == "enabled",
            sensitivity=3,
            enable_dynamic_threshold=False,
        )
        report["collision_configuration_preserved"] = False
        report["collision_configuration_restored"] = (
            report["collision_before"] != desired
        )
        if report["collision_configuration_restored"]:
            request = SetCollisionDetectionRequest()
            request.config.CopyFrom(before)
            request.config.is_enable = native_collision == "enabled"
            request.config.sensitivity = 3
            request.config.enable_dynamic_threshold = False
            rpc(set_collision, request)

    configured = rpc(get_collision, CommonRequest()).config
    report["collision_after"] = collision_fields(configured)
    assert report["collision_after"] == desired, "collision configuration verification failed"

    state = robot.get_motion_control_status()
    report["controller_before"] = {
        "mode": int(state.mode),
        "control_mode": int(state.control_mode),
        "error_code": int(state.error_code),
        "error_msg": str(state.error_msg),
    }
    assert not list(state.collision_pairs_1) and not list(state.collision_pairs_2)
    if "collision detected" in str(state.error_msg).lower():
        raise RuntimeError("native collision remains active; refusing automatic recovery")
    soft_stop_was_active = int(state.mode) == 0

    if phase == "start":
        if (
            int(state.mode) != 1
            or int(state.control_mode) != 1
            or int(state.error_code) != 0
            or str(state.error_msg)
        ):
            raise RuntimeError("START gate requires healthy position-control state")
    elif int(state.error_code) != 0:
        clear_result = int(robot.clear_motion_control_error())
        report["clear_non_collision_error_result"] = clear_result
        if clear_result != 0:
            raise RuntimeError("failed to clear non-collision motion-control error")
        time.sleep(0.4)
        state = robot.get_motion_control_status()
        if int(state.error_code) != 0 or "collision detected" in str(state.error_msg).lower():
            raise RuntimeError("non-collision motion-control error did not clear")

    if phase != "start" and int(state.control_mode) != 1:
        mode_result = int(robot.set_control_mode(1))
        report["position_mode_result"] = mode_result
        if mode_result != 0:
            raise RuntimeError("failed to enter position mode")
        time.sleep(0.8)

    state = robot.get_motion_control_status()
    if phase != "start":
        # set_control_mode() may briefly report mode=0 while the controller
        # transitions. This wait is also required after clearing a
        # controller STOP: the initial mode can be 0 even though the mode
        # switch is already recovering it without a software SafeStop.
        settle_deadline = time.monotonic() + 4.0
        while (
            int(state.mode) == 0
            and int(state.error_code) == 0
            and not list(state.collision_pairs_1)
            and not list(state.collision_pairs_2)
            and time.monotonic() < settle_deadline
        ):
            time.sleep(0.1)
            state = robot.get_motion_control_status()
    if phase != "start" and soft_stop_was_active and int(state.mode) == 0:
        reply = rpc(safe_stop, CommonRequest(data=1))
        report["soft_stop_reset"] = {
            "result": int(reply.result),
            "reason": str(reply.reason),
        }
        time.sleep(0.5)
    elif phase != "start" and int(state.mode) == 0:
        raise RuntimeError(
            "controller stopped unexpectedly while switching control mode; "
            "refusing to treat it as a pre-existing soft stop"
        )

    state = robot.get_motion_control_status()
    if (
        int(state.mode) != 1
        or int(state.control_mode) != 1
        or int(state.error_code) != 0
        or str(state.error_msg)
        or list(state.collision_pairs_1)
        or list(state.collision_pairs_2)
    ):
        raise RuntimeError("controller did not reach a healthy position-control state")

    verified = rpc(get_collision, CommonRequest()).config
    assert collision_fields(verified) == desired, "collision protection changed during preflight"
    if phase == "prepare":
        report.update(
            status="PASS_PREPARED_CONTROLLER",
            controller_after={
                "mode": int(state.mode),
                "control_mode": int(state.control_mode),
                "error_code": int(state.error_code),
                "error_msg": str(state.error_msg),
            },
            stationary_samples=0,
        )
        return report

    required_samples = 5 if phase == "start" else 20
    previous_stamp = 0
    stable = 0
    max_speed = 0.0
    deadline = time.monotonic() + (1.5 if phase == "start" else 4)
    while time.monotonic() < deadline and stable < required_samples:
        state = robot.get_motion_control_status()
        joints = robot.get_joint_states()
        speed = max(abs(float(j["velocity"])) for j in joints["states"])
        max_speed = max(max_speed, speed)
        stamp = int(joints["timestamp"])
        healthy = (
            int(state.mode) == 1
            and int(state.control_mode) == 1
            and int(state.error_code) == 0
            and not str(state.error_msg)
            and not list(state.collision_pairs_1)
            and not list(state.collision_pairs_2)
            and speed < 0.01
            and stamp > previous_stamp
        )
        stable = stable + 1 if healthy else 0
        previous_stamp = stamp
        time.sleep(0.05)
    if stable < required_samples:
        raise RuntimeError("robot did not reach a healthy stationary position-control state")

    verified = rpc(get_collision, CommonRequest()).config
    assert collision_fields(verified) == desired, "collision protection changed during preflight"
    report.update(
        status="PASS_READY_FOR_INFERENCE",
        controller_after={
            "mode": int(state.mode),
            "control_mode": int(state.control_mode),
            "error_code": int(state.error_code),
            "error_msg": str(state.error_msg),
        },
        stationary_samples=stable,
        stationary_samples_required=required_samples,
        max_joint_speed_rad_s=max_speed,
    )
    return report

class ControllerPreflight:
    """Reusable DDS channel; never initializes/releases GDK or sends trajectories."""

    def __init__(self, robot, *, node_suffix="executor"):
        from agibot_gdk import dds
        import mc_msgs_pb.mc_service_pb2 as messages
        from genie_msgs_pb.msg.CommonRequest_pb2 import CommonRequest
        from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse

        if ROBOT_ID not in Path("/data/version/aid_info.yaml").read_text():
            raise RuntimeError("wrong robot")
        self.robot = robot
        self.CommonRequest = CommonRequest
        self.SetCollisionDetectionRequest = messages.SetCollisionDetectionConfigRequest
        self.node = dds.Node("agi1_faststart_preflight_" + node_suffix + "_" + uuid.uuid4().hex[:8])
        self.condition = threading.Condition()
        self.pending = set()
        self.replies = {}
        self.owner_thread = threading.get_ident()
        self.created_at = time.monotonic()
        qos = dds.GDKQoS()

        def receive(reply, *_):
            with self.condition:
                # Only our outstanding UUIDs can satisfy a check; discard
                # other GDK clients' replies instead of accumulating them.
                if reply.uuid in self.pending:
                    self.replies[reply.uuid] = reply
                    self.condition.notify_all()

        self.subscriptions = [
            self.node.create_subscriber("/MotionControlService/" + name + "/response", kind, qos, receive)
            for name, kind in (("GetCollisionDetectionConfig", messages.GetCollisionDetectionConfigResponse),
                               ("SetCollisionDetectionConfig", CommonResponse),
                               ("SafeStop", CommonResponse))
        ]
        self.get_collision = self.node.create_publisher(
            "/MotionControlService/GetCollisionDetectionConfig/request", CommonRequest, qos)
        self.set_collision = self.node.create_publisher(
            "/MotionControlService/SetCollisionDetectionConfig/request", self.SetCollisionDetectionRequest, qos)
        self.safe_stop = self.node.create_publisher(
            "/MotionControlService/SafeStop/request", CommonRequest, qos)
        self.last_report = None

    def rpc(self, publisher, request):
        request.uuid = str(uuid.uuid4())
        with self.condition:
            self.pending.add(request.uuid)
        try:
            publisher.publish(request)
            deadline = time.monotonic() + 4.0
            with self.condition:
                while request.uuid not in self.replies:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("controller response timeout")
                    self.condition.wait(remaining)
                reply = self.replies.pop(request.uuid)
            if int(reply.result) != 0:
                raise RuntimeError(str(reply))
            return reply
        finally:
            with self.condition:
                self.pending.discard(request.uuid)
                self.replies.pop(request.uuid, None)

    def check(self, *, phase="prepare", native_collision="enabled"):
        if threading.get_ident() != self.owner_thread:
            raise RuntimeError("controller preflight must run on its GDK owner thread")
        began = time.monotonic()
        # Preserve the original discovery allowance, but pay it during
        # PREPARE. A fully prewarmed channel has no START-time sleep.
        remaining = .6 - (began - self.created_at)
        if remaining > 0:
            time.sleep(remaining)
        report = {}
        self.last_report = report
        try:
            return check_controller(
                self.robot, self.rpc, self.get_collision, self.set_collision,
                self.safe_stop, self.CommonRequest, self.SetCollisionDetectionRequest,
                phase=phase, native_collision=native_collision, report=report)
        finally:
            report.update(controller_check_s=time.monotonic() - began,
                          connection_reused=True, runtime_variant=RUNTIME_VARIANT)

    def close(self):
        # GDK ownership remains with the caller. Release local DDS references
        # before its gdk_release(), never release the shared SDK here.
        self.subscriptions.clear()
        self.get_collision = self.set_collision = self.safe_stop = None
        self.node = None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("full", "prepare", "start"), default="full")
    parser.add_argument("--native-collision", choices=("enabled", "disabled"), default="enabled")
    args = parser.parse_args(argv)
    import agibot_gdk as g
    if g.gdk_init() != g.GDKRes.kSuccess:
        raise RuntimeError("preflight GDK initialization failed")
    session = None
    try:
        session = ControllerPreflight(g.Robot(), node_suffix=args.phase)
        return session.check(phase=args.phase, native_collision=args.native_collision)
    finally:
        if session is not None:
            print("AGI1_PREFLIGHT=" + json.dumps(session.last_report or {"status": "FAILED_PREFLIGHT"}), flush=True)
            session.close()
        g.gdk_release()


if __name__ == "__main__":
    main()
