"""Task-bound human placement evidence; no robot, MQTT, or hardware imports."""

import json
import math
import re
import time
import uuid


ROBOT_ID = "G2A0104C300331"
OPERATOR_RELEASE_DISCARDED = "DISCARDED_OPERATOR_RELEASE_CONFIRMATION_REQUIRED"


def validate_operator_execution_profile(profile):
    """A release window must end before withdrawal can require its own decision."""
    if (profile.get("full_h16") is True
            or profile.get("reobserve_each_release_action") is not True
            or profile.get("reobserve_before_predicted_release") is not True):
        raise ValueError("operator-confirmed execution requires isolated release actions; use the new H4x2 profile")


def discard_release_prediction(progress, state, report, workflow):
    """Resolve an admitted prediction as skipped, then publish its terminal receipt.

    The executor caller holds its state lock. This is protocol accounting only;
    neither a rejection nor a completed action, and it grants no motion permission.
    """
    receipt = dict(sequence=progress.sequence, status=OPERATOR_RELEASE_DISCARDED,
                   acknowledgement="no_motion", skipped=True, executed=False,
                   workflow=dict(workflow))
    progress.finish(verified=False, skipped=True)
    report["receipts"].append(receipt)
    state.update(ready=False, status="WAITING_OPERATOR_RELEASE_CONFIRMATION",
                 sequence=progress.sequence, last_receipt=receipt)
    return receipt


def checkpoint_identity(value):
    if (
        not isinstance(value, dict)
        or set(value) != {"schema", "model_path", "checkpoint_fingerprint"}
        or type(value.get("schema")) is not int
        or value["schema"] != 1
        or not isinstance(value.get("model_path"), str)
        or not value["model_path"].startswith("/")
        or not isinstance(value.get("checkpoint_fingerprint"), str)
        or re.fullmatch(r"[0-9a-f]{64}", value["checkpoint_fingerprint"]) is None
    ):
        raise ValueError("invalid operator-confirmation checkpoint identity")
    return dict(value)


def _positive_ns(value):
    return type(value) is int and value > 0


def _gripper(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not -.805 <= value <= .02:
        raise ValueError("invalid operator-confirmation gripper feedback")
    return float(value)


def _pose(value):
    if not isinstance(value, (list, tuple)) or len(value) != 7:
        raise ValueError("operator confirmation requires a seven-value anchor pose")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in value):
        raise ValueError("invalid operator-confirmation anchor pose")
    if sum(float(v) ** 2 for v in value[3:]) <= 0:
        raise ValueError("invalid operator-confirmation anchor quaternion")
    return [float(v) for v in value]


def _anchor_matches(a, b, translation_m, rotation_deg):
    a, b = _pose(a), _pose(b)
    distance = math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:3], b[:3])))
    norm = math.sqrt(sum(x*x for x in a[3:]) * sum(x*x for x in b[3:]))
    dot = abs(sum(x*y for x, y in zip(a[3:], b[3:]))) / norm
    angle = math.degrees(2 * math.acos(min(1., dot)))
    return distance <= translation_m and angle <= rotation_deg


class OperatorConfirmationRejected(RuntimeError):
    pass


class OperatorPlacementGate:
    """One executor epoch, two independent one-use decisions, live anchor binding."""

    def __init__(self, task_id, identity, *, translation_m, rotation_deg=.02):
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 256:
            raise ValueError("operator placement confirmation requires AGI1_TASK_ID")
        if type(translation_m) not in (int, float) or not 0 < translation_m <= .01:
            raise ValueError("invalid operator anchor translation tolerance")
        if type(rotation_deg) not in (int, float) or not 0 < rotation_deg <= 2:
            raise ValueError("invalid operator anchor rotation tolerance")
        self.task_id = task_id
        self.identity = checkpoint_identity(identity)
        self.epoch = uuid.uuid4().hex
        self.translation_m = translation_m
        self.rotation_deg = rotation_deg
        self.pending = None
        self.confirmations = {}
        self.release_anchor = None
        self.release_authorized = False
        self.release_execution_ns = None
        self.fully_open_ns = None

    def begin(self, stage, pose, held, feedback_ns):
        if self.pending is not None:
            raise ValueError("operator confirmation already pending")
        if stage not in ("release", "placement"):
            raise ValueError("unknown operator-confirmation stage")
        if stage == "release" and self.release_execution_ns is not None:
            raise ValueError("release was already executed")
        if stage == "placement" and self.fully_open_ns is None:
            raise ValueError("placement confirmation requires verified fully-open feedback")
        if stage == "placement" and "placement" in self.confirmations:
            raise ValueError("placement already confirmed")
        held = _gripper(held)
        if not _positive_ns(feedback_ns):
            raise ValueError("operator confirmation requires fresh feedback")
        prompt = (
            "请现场确认工件两端已被目标槽可靠支撑、位置正确，允许下一次新观测推理松爪；拒绝或取消将保持夹爪并终止。"
            if stage == "release" else
            "夹爪已完成张开、机械臂尚未撤回。请现场确认工件仍正确落座且稳定；拒绝或取消将保持当前状态并终止。"
        )
        self.pending = dict(
            confirmation_id=uuid.uuid4().hex, stage=stage, prompt=prompt,
            task_id=self.task_id, checkpoint_identity=dict(self.identity),
            executor_epoch=self.epoch, requested_monotonic_ns=time.monotonic_ns(),
            anchor_pose=_pose(pose), gripper_position=float(held),
            requested_feedback_ns=feedback_ns,
        )
        return dict(self.pending)

    def decide(self, request):
        pending = self.pending
        if pending is None or "decision" in pending:
            raise ValueError("operator confirmation is absent or already consumed")
        for key in ("confirmation_id", "stage", "task_id", "checkpoint_identity", "executor_epoch"):
            if request.get(key) != pending[key]:
                raise ValueError("operator confirmation identity mismatch: " + key)
        if request.get("decision") not in ("confirm", "reject", "cancel"):
            raise ValueError("operator decision must be confirm, reject, or cancel")
        pending.update(decision=request["decision"], decision_received_monotonic_ns=time.monotonic_ns())
        return dict(status=("OPERATOR_CONFIRMED" if request["decision"] == "confirm"
                            else "OPERATOR_REJECTED"), accepted=True, stage=pending["stage"],
                    confirmation_id=pending["confirmation_id"], acknowledgement="no_motion")

    def consume(self, pose, held, feedback_ns):
        pending = self.pending
        if pending is None or "decision" not in pending:
            raise ValueError("operator decision has not arrived")
        self.pending = None
        if pending["decision"] != "confirm":
            raise OperatorConfirmationRejected("operator %s at %s stage" % (pending["decision"], pending["stage"]))
        held = _gripper(held)
        if (
            not _positive_ns(feedback_ns)
            or feedback_ns <= pending["requested_feedback_ns"]
            or not _anchor_matches(pending["anchor_pose"], pose, self.translation_m, self.rotation_deg)
            or abs(float(held) - pending["gripper_position"]) > .01
        ):
            raise RuntimeError("robot anchor changed during operator confirmation")
        evidence = dict(pending, confirmed_monotonic_ns=time.monotonic_ns(), confirmed_feedback_ns=feedback_ns)
        self.confirmations[pending["stage"]] = evidence
        if pending["stage"] == "release":
            self.release_anchor = dict(pose=_pose(pose), held=float(held), feedback_ns=feedback_ns)
            self.release_authorized = False
        return dict(evidence)

    def release_is_authorized(self, pose, held, observation_ns):
        held = _gripper(held)
        if self.release_execution_ns is not None:
            return True
        anchor = self.release_anchor
        if anchor is None:
            return False
        if (
            not _anchor_matches(anchor["pose"], pose, self.translation_m, self.rotation_deg)
            or abs(float(held) - anchor["held"]) > .01
        ):
            self.release_anchor = None
            self.confirmations.pop("release", None)
            self.release_authorized = False
            return False
        if not _positive_ns(observation_ns) or observation_ns <= anchor["feedback_ns"]:
            raise ValueError("operator release requires a fresh observation after confirmation")
        self.release_authorized = True
        return True

    def note_closed_motion(self, pose, held):
        """A later closed prediction never turns approval into permanent release permission."""
        held = _gripper(held)
        if self.release_execution_ns is None and self.release_anchor is not None:
            anchor = self.release_anchor
            if (
                not _anchor_matches(anchor["pose"], pose, self.translation_m, self.rotation_deg)
                or abs(float(held) - anchor["held"]) > .01
            ):
                self.release_anchor = None
                self.confirmations.pop("release", None)
            self.release_authorized = False

    def note_release_executed(self, held):
        held = _gripper(held)
        if held >= -.03 and self.fully_open_ns is None:
            # A small opening followed by a closed prediction is not a
            # permanent permission to open on some later model cycle.
            self.release_anchor = None
            self.release_authorized = False
            self.release_execution_ns = None
            self.confirmations.pop("release", None)
            return
        if self.release_execution_ns is None:
            if not self.release_authorized or "release" not in self.confirmations:
                raise RuntimeError("opening feedback lacks operator release authorization")
            self.release_execution_ns = time.monotonic_ns()
        if -.805 <= held <= -.70 and self.fully_open_ns is None:
            self.fully_open_ns = time.monotonic_ns()

    def completion_proof(self):
        proof = dict(
            verified=True, source="operator", robot_id=ROBOT_ID, task_id=self.task_id,
            checkpoint_identity=dict(self.identity), executor_epoch=self.epoch,
            release_execution_monotonic_ns=self.release_execution_ns,
            fully_open_monotonic_ns=self.fully_open_ns,
            release_confirmation=self.confirmations.get("release"),
            placement_confirmation=self.confirmations.get("placement"),
        )
        return validate_placement_verification(proof, self.task_id, self.identity)


def validate_placement_verification(proof, task_id, expected_checkpoint_identity):
    """Reject absent, replayed, cross-task, or pre-release completion evidence."""
    identity = checkpoint_identity(expected_checkpoint_identity)
    if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 256:
        raise ValueError("invalid expected placement task id")
    if not isinstance(proof, dict) or proof.get("verified") is not True or proof.get("source") != "operator":
        raise ValueError("verified operator placement evidence is required")
    if (proof.get("robot_id") != ROBOT_ID or proof.get("task_id") != task_id
            or proof.get("checkpoint_identity") != identity
            or not isinstance(proof.get("executor_epoch"), str)
            or re.fullmatch(r"[0-9a-f]{32}", proof["executor_epoch"]) is None):
        raise ValueError("placement evidence task/checkpoint/executor identity mismatch")
    events = []
    identifiers = []
    for stage in ("release", "placement"):
        evidence = proof.get(stage + "_confirmation")
        if not isinstance(evidence, dict):
            raise ValueError("missing independent %s confirmation" % stage)
        for key, expected in (("task_id", task_id), ("checkpoint_identity", identity),
                              ("executor_epoch", proof["executor_epoch"]), ("stage", stage),
                              ("decision", "confirm")):
            if evidence.get(key) != expected:
                raise ValueError("invalid %s confirmation %s" % (stage, key))
        identifier = evidence.get("confirmation_id")
        if not isinstance(identifier, str) or re.fullmatch(r"[0-9a-f]{32}", identifier) is None:
            raise ValueError("invalid confirmation id")
        identifiers.append(identifier)
        stamps = [evidence.get(key) for key in (
            "requested_monotonic_ns", "decision_received_monotonic_ns", "confirmed_monotonic_ns"
        )]
        if not all(_positive_ns(v) for v in stamps) or not stamps[0] <= stamps[1] <= stamps[2]:
            raise ValueError("invalid confirmation time ordering")
        if not (all(_positive_ns(evidence.get(k)) for k in ("requested_feedback_ns", "confirmed_feedback_ns"))
                and evidence["requested_feedback_ns"] < evidence["confirmed_feedback_ns"]):
            raise ValueError("confirmation lacks fresh robot feedback")
        _pose(evidence.get("anchor_pose"))
        _gripper(evidence.get("gripper_position"))
        events.append(stamps)
    release_ns = proof.get("release_execution_monotonic_ns")
    open_ns = proof.get("fully_open_monotonic_ns")
    if (identifiers[0] == identifiers[1] or not _positive_ns(release_ns) or not _positive_ns(open_ns)
            or not events[0][2] <= release_ns <= open_ns <= events[1][0]):
        raise ValueError("placement confirmation must be independent and follow verified release")
    return json.loads(json.dumps(proof, allow_nan=False))
