#!/usr/bin/env python3
"""Stop this model_1030 worker and its exactly identified residual services."""

import errno
import fcntl
import json
import os
import signal
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Process:
    pid: int
    ppid: int
    starttime: int
    argv: tuple[str, ...]
    state: str = "S"


def read_process(pid: int, proc_root: Path = Path("/proc")) -> Process | None:
    """Read stable Linux identity; a PID alone is never an ownership record."""
    directory = proc_root / str(pid)
    try:
        before = (directory / "stat").read_text()
        argv = tuple(
            argument.decode(errors="surrogateescape")
            for argument in (directory / "cmdline")
            .read_bytes()
            .rstrip(b"\0")
            .split(b"\0")
        )
        after = (directory / "stat").read_text()
        # comm can contain spaces and parentheses; fields after its final ')'
        # start at stat field 3. starttime is field 22.
        first = before[before.rindex(")") + 2 :].split()
        last = after[after.rindex(")") + 2 :].split()
        if (first[1], first[19]) != (last[1], last[19]):
            return None
        return Process(pid, int(last[1]), int(last[19]), argv, last[0])
    except (
        FileNotFoundError,
        ProcessLookupError,
        PermissionError,
        ValueError,
        IndexError,
    ):
        return None


def processes() -> list[Process]:
    found = []
    for directory in Path("/proc").iterdir():
        if directory.name.isdigit():
            process = read_process(int(directory.name))
            if process is not None:
                found.append(process)
    return sorted(found, key=lambda process: process.pid)


def python_script(argv: tuple[str, ...]) -> str | None:
    if not argv or not Path(argv[0]).name.startswith("python"):
        return None
    index = 1
    while index < len(argv) and argv[index] in (
        "-u",
        "-B",
        "-E",
        "-I",
        "-s",
        "-S",
        "-v",
        "-q",
        "-x",
        "-O",
        "-OO",
    ):
        index += 1
    if index == len(argv) or argv[index].startswith("-"):
        return None
    return argv[index]


def option_value(argv: tuple[str, ...], option: str) -> str | None:
    if argv.count(option) != 1:
        return None
    index = argv.index(option) + 1
    return argv[index] if index < len(argv) else None


def is_worker(process: Process, root: Path) -> bool:
    return python_script(process.argv) == str(root / "agi1_xichong_mqtt_worker.py")


def is_orphan_policy(process: Process, root: Path, config: dict) -> bool:
    return (
        process.ppid == 1
        and python_script(process.argv)
        == str(root / "runtime/agibot/scripts/run_agi1_policy_server.py")
        and option_value(process.argv, "--model-path") == config["model_path"]
        and option_value(process.argv, "--port") == str(config["policy_port"])
    )


def current_identity(expected: Process) -> Process | None:
    current = read_process(expected.pid)
    if (
        current is None
        or current.state == "Z"
        or current.starttime != expected.starttime
    ):
        return None
    return current


def send_checked_signal(expected: Process, matches, signum: int) -> bool:
    """Recheck ownership, pin the PID when supported, then signal that process."""
    current = current_identity(expected)
    if current is None:
        return False
    if not matches(current) or current.argv != expected.argv:
        raise RuntimeError(f"拒绝停止 PID {expected.pid}：进程身份或父进程已改变")
    descriptor = None
    try:
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            try:
                descriptor = os.pidfd_open(expected.pid)
            except OSError as error:
                if error.errno not in (errno.ENOSYS, errno.EINVAL):
                    raise
        # Opening a pidfd may race a process exit/PID reuse. Revalidate after it.
        current = current_identity(expected)
        if current is None:
            return False
        if not matches(current) or current.argv != expected.argv:
            raise RuntimeError(f"拒绝停止 PID {expected.pid}：进程身份或父进程已改变")
        if descriptor is not None:
            signal.pidfd_send_signal(descriptor, signum)
        else:
            os.kill(expected.pid, signum)
        return True
    except ProcessLookupError:
        return False
    finally:
        if descriptor is not None:
            os.close(descriptor)


def wait_exit(expected: Process, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while current_identity(expected) is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.1, remaining))
    return True


def stop_process(expected: Process, matches, steps: tuple) -> None:
    for signum, timeout_s in steps:
        if not send_checked_signal(expected, matches, signum):
            return
        print(f"PID {expected.pid}: {signal.Signals(signum).name}", flush=True)
        if wait_exit(expected, timeout_s):
            return
    raise RuntimeError(f"PID {expected.pid} 尚未退出，未启动新 Worker")


@contextmanager
def worker_lock(root: Path):
    # The test version shares robot ownership with the original Worker.
    path = (Path('/home/minth/xichong_agi1_model_1030_local/app/mqtt_tasks/worker.lock')
            if root.resolve() == HERE.resolve() else root / 'mqtt_tasks/worker.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    # The existing inode and its ownership record remain intact.
    with path.open("a+") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                "仍有 Worker 持有 worker.lock，未清理或启动其他服务"
            ) from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def cleanup(root: Path, worker) -> None:
    config = json.loads((root / "config.json").read_text())

    def worker_matches(process):
        return is_worker(process, root)

    def policy_matches(process):
        return is_orphan_policy(process, root, config)

    for process in processes():
        if worker_matches(process):
            # A Worker can own robot execution. Allow its own shutdown only;
            # never force-kill it or its process group here.
            stop_process(process, worker_matches, ((signal.SIGTERM, 120),))
    with worker_lock(root):
        # Recover pure orphan policy servers first: a previous CUDA failure can
        # leave INT/TERM pending and prevent recorded-runtime cleanup completing.
        for process in processes():
            if policy_matches(process):
                # This exact PPID=1 process is an inference server only. It has
                # no robot executor; CUDA may require KILL after INT and TERM.
                stop_process(
                    process,
                    policy_matches,
                    ((signal.SIGINT, 10), (signal.SIGTERM, 5), (signal.SIGKILL, 5)),
                )
        # Failures here (including remote cleanup failures) must stop a restart.
        worker.cleanup_recorded_runtime(config)
        worker.require_free_local_ports(
            (config["policy_port"],), "AGI1 restart cleanup"
        )
    print("新版 Worker 及残留模型服务清理完成，模型端口已释放。", flush=True)


def main() -> None:
    import agi1_xichong_mqtt_worker as worker

    try:
        cleanup(HERE, worker)
    except Exception as error:
        print(f"清理失败：{error}", file=sys.stderr, flush=True)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
