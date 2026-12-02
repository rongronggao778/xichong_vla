"""Own a pure-compute robot planner through the lifetime of this test Worker."""
from dataclasses import dataclass
from collections import deque
import json
from pathlib import Path
import queue
import shlex
import subprocess
import threading
import time


@dataclass
class PlannerOwner:
    process: object
    log_stream: object
    reader: object
    identity: dict
    heartbeat_stop: object = None
    heartbeat_thread: object = None


def start_owner_heartbeat(owner, *, interval_s=2):
    """Keep the pure planner owned even when SSH would leave a half-open pipe."""
    owner.heartbeat_stop = threading.Event()

    def heartbeat():
        while not owner.heartbeat_stop.wait(interval_s):
            if owner.process.poll() is not None:
                return
            try:
                owner.process.stdin.write('HEARTBEAT\n')
                owner.process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                return

    owner.heartbeat_thread = threading.Thread(target=heartbeat, daemon=True)
    owner.heartbeat_thread.start()


def start_planner_service(config, release, log_path, *, timeout_s=120):
    from agibot.scripts import run_agi2_groot as launcher

    release = Path(release)
    arguments = ['python3', '-u', str(release / 'g2_faststart_planner_service.py'),
                 '--source', str(release), '--run-root', str(Path(config['robot_deploy_root']) / 'runs'),
                 '--owner-stdin', '--owner-timeout-s', '20']
    remote = 'source /home/agi/app/env.sh /home/agi/app >/dev/null && exec ' + shlex.join(arguments)
    command = launcher.ssh_base(config) + [config['robot_ssh'], shlex.join(['bash', '-lc', remote])]
    log = Path(log_path).open('a', buffering=1)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    replies = queue.Queue()
    recent_output = deque(maxlen=12)

    def read_output():
        try:
            for line in process.stdout:
                log.write(line)
                recent_output.append(line.rstrip())
                if line.startswith('FASTSTART_PLANNER_READY='):
                    replies.put(line.split('=', 1)[1])
        finally:
            replies.put(None)

    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    owner = PlannerOwner(process, log, reader, {})
    try:
        message = replies.get(timeout=timeout_s)
        if message is None:
            detail = '\n'.join(recent_output)
            raise RuntimeError('pure-compute planner exited before readiness; see '
                               + str(log_path) + ('\n' + detail if detail else ''))
        identity = json.loads(message)
        if identity.get('source') != str(release) or type(identity.get('pid')) is not int:
            raise RuntimeError('pure-compute planner readiness identity mismatch')
        if process.poll() is not None:
            raise RuntimeError('pure-compute planner exited immediately after readiness')
        owner.identity = {**identity, 'ssh_pid': process.pid,
                          'script': str(release / 'g2_faststart_planner_service.py')}
        start_owner_heartbeat(owner)
        return owner
    except BaseException:
        stop_planner_service(owner)
        raise


def stop_planner_service(owner):
    if owner is None:
        return
    process = owner.process
    try:
        if owner.heartbeat_stop is not None:
            owner.heartbeat_stop.set()
        if owner.heartbeat_thread is not None:
            owner.heartbeat_thread.join(timeout=3)
            if owner.heartbeat_thread.is_alive():
                # Break only this owned SSH pipe if a write was blocked.
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=5)
                owner.heartbeat_thread.join(timeout=2)
                if owner.heartbeat_thread.is_alive():
                    raise RuntimeError('pure-compute planner owner writer did not stop')
        if process.poll() is None:
            try:
                process.stdin.write('STOP\n')
                process.stdin.flush()
                process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                # Closing this exact SSH connection also closes the remote
                # owner's stdin; no robot/control process is signalled.
                process.terminate()
                process.wait(timeout=5)
    finally:
        owner.reader.join(timeout=2)
        if not owner.reader.is_alive():
            owner.log_stream.close()


def prepare_prewarmed_controller(config):
    """Use the already initialized executor; never replay a lost request."""
    from agibot.tools.g2_executor_client import PersistentExecutorClient

    with PersistentExecutorClient(config['executor_tunnel_port'], timeout_s=20) as client:
        result = client.request({'op': 'prepare_controller', 'runtime_variant': 'dagger_agi1_20261201'})
    if (result.get('status') != 'PASS_PREPARED_CONTROLLER'
            or result.get('runtime_variant') != 'dagger_agi1_20261201'
            or result.get('connection_reused') is not True):
        raise RuntimeError('prewarmed controller check failed: ' + repr(result))
    return result
