"""Own a pure-compute robot planner through the lifetime of this test Worker."""
from dataclasses import dataclass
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


def start_planner_service(config, release, log_path, *, timeout_s=120):
    from agibot.scripts import run_agi2_groot as launcher

    release = Path(release)
    arguments = ['python3', '-u', str(release / 'g2_faststart_planner_service.py'),
                 '--source', str(release), '--run-root', str(Path(config['robot_deploy_root']) / 'runs'),
                 '--owner-stdin']
    remote = 'source /home/agi/app/env.sh /home/agi/app >/dev/null && exec ' + shlex.join(arguments)
    command = launcher.ssh_base(config) + [config['robot_ssh'], shlex.join(['bash', '-lc', remote])]
    log = Path(log_path).open('a', buffering=1)
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1, start_new_session=True)
    replies = queue.Queue()

    def read_output():
        try:
            for line in process.stdout:
                log.write(line)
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
            raise RuntimeError('pure-compute planner exited before readiness; see ' + str(log_path))
        identity = json.loads(message)
        if identity.get('source') != str(release) or type(identity.get('pid')) is not int:
            raise RuntimeError('pure-compute planner readiness identity mismatch')
        if process.poll() is not None:
            raise RuntimeError('pure-compute planner exited immediately after readiness')
        owner.identity = {**identity, 'ssh_pid': process.pid,
                          'script': str(release / 'g2_faststart_planner_service.py')}
        return owner
    except BaseException:
        stop_planner_service(owner)
        raise


def stop_planner_service(owner):
    if owner is None:
        return
    process = owner.process
    try:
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
        result = client.request({'op': 'prepare_controller', 'runtime_variant': 'faststart_20261104'})
    if (result.get('status') != 'PASS_PREPARED_CONTROLLER'
            or result.get('runtime_variant') != 'faststart_20261104'
            or result.get('connection_reused') is not True):
        raise RuntimeError('prewarmed controller check failed: ' + repr(result))
    return result
