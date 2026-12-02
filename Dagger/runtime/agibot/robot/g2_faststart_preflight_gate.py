"""Serialize START checks onto the executor's GDK owner thread."""
import threading

RUNTIME_VARIANT = "dagger_agi1_20261201"


class ControllerCheckGate:
    def __init__(self, state, lock, requests, check, *, timeout_s=20.0):
        self.state, self.lock, self.requests, self.check = state, lock, requests, check
        self.timeout_s = timeout_s

    def request(self, command):
        if command.get("runtime_variant") != RUNTIME_VARIANT:
            raise ValueError("controller preflight runtime identity mismatch")
        job = dict(op="prepare_controller", done=threading.Event(), abandoned=False)
        with self.lock:
            if (self.state.get("status") != "PREWARMED"
                    or self.state.get("ready")
                    or self.state.get("controller_preflight_passed")):
                raise ValueError("controller preflight requires an unchecked PREWARMED executor")
            self.requests.put_nowait(job)
            self.state["status"] = "CHECKING_CONTROLLER"
        if not job["done"].wait(self.timeout_s):
            with self.lock:
                job["abandoned"] = True
                self.state.update(status="CONTROLLER_PREFLIGHT_FAILED", controller_preflight_passed=False)
            raise TimeoutError("controller preflight did not finish")
        if "error" in job:
            raise RuntimeError(job["error"])
        return job["report"]

    def process(self, job):
        """Called only by wait_for_session_arm on the main GDK thread."""
        try:
            with self.lock:
                if job["abandoned"]:
                    raise TimeoutError("controller preflight request was abandoned")
            report = self.check()
            if report.get("status") != "PASS_PREPARED_CONTROLLER":
                raise RuntimeError("controller did not pass START preflight")
            with self.lock:
                if job["abandoned"]:
                    raise TimeoutError("controller preflight request was abandoned")
                job["report"] = report
                self.state.update(status="PREWARMED", controller_preflight_passed=True,
                                  controller_check_s=report["controller_check_s"],
                                  controller_connection_reused=report["connection_reused"])
        except BaseException as error:
            with self.lock:
                self.state.update(status="CONTROLLER_PREFLIGHT_FAILED", controller_preflight_passed=False)
                job["error"] = str(error)
            raise
        finally:
            job["done"].set()

    def require_for_arm(self):
        """Caller already holds the executor state lock."""
        if (self.state.get("status") != "PREWARMED"
                or self.state.get("ready")
                or self.state.get("controller_preflight_passed") is not True):
            raise ValueError("executor START requires a successful fresh controller preflight")
