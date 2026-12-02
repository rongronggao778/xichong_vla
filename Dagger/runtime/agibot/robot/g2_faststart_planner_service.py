#!/usr/bin/env python3
"""Worker-owned static IK/geometry cache, with no GDK/DDS or motion API.

Only the pure replay solver runs in this process. Each request reads a fresh
per-task anchor and trajectory; no observation, joint state or plan is cached.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import socket
import sys
import time
import types
import uuid

from g2_faststart_planner_client import MAX_FRAME, SCHEMA, socket_path

MODEL = Path('/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf')
SRDF = Path('/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/G2_t2_crsB_omnipicker.srdf')
CONFIG = Path('/home/agi/app/bin/motion-control/configuration/robot/G2_t2_crsB/model/right_arm.yaml')


def asset_identity(path):
    path = Path(path).resolve()
    info = path.stat()
    return dict(resolved=str(path), dev=info.st_dev, ino=info.st_ino,
                size=info.st_size, mtime_ns=info.st_mtime_ns, ctime_ns=info.st_ctime_ns,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def asset_stat_matches(path, expected):
    p = Path(path).resolve(); s = p.stat()
    return all(expected[k] == value for k, value in dict(
        resolved=str(p), dev=s.st_dev, ino=s.st_ino, size=s.st_size,
        mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns).items())


class PlannerService:
    def __init__(self, source, run_root, *, replay=None, model=MODEL, srdf=SRDF,
                 joint_config=CONFIG, package_root='/home/agi/app/share'):
        self.source = Path(source).resolve()
        self.run_root = Path(run_root).resolve()
        if self.source.parent.name != 'releases' or self.run_root != self.source.parent.parent / 'runs':
            raise ValueError('planner source/run root must belong to one isolated release deployment')
        if replay is None:
            import replay_g2_joint_ik_offline as replay
        self.replay = replay
        self.instance_id = uuid.uuid4().hex
        self.cache = {}
        self.jobs_completed = 0
        self.args = types.SimpleNamespace(
            solver=self.source / 'g2_joint_anchored_trajectory.py', urdf=Path(model),
            srdf=Path(srdf), joint_config=Path(joint_config), package_root=str(package_root),
            position_tolerance_m=1e-7, rotation_tolerance_rad=2e-7)
        before = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            runtime, cache_hit = self.replay._load_runtime(self.args, self.cache)
        if cache_hit or not self.cache or runtime.get('collision') is None:
            raise RuntimeError('static planner preload did not create geometry cache')
        paths = {self.args.solver, self.args.urdf, self.args.srdf, self.args.joint_config,
                 self.source / 'continuous_profile.json', *runtime['mesh_paths']}
        self.assets = {str(p): asset_identity(p) for p in paths}
        self.preload_s = time.monotonic() - before
        self.closed = False

    def check_assets(self):
        # replay also checks its runtime key and mesh signatures for every solve.
        for path, expected in self.assets.items():
            if not asset_stat_matches(path, expected):
                raise RuntimeError('planner static asset changed after warmup: ' + path)

    def checked_job(self, value):
        if not isinstance(value, str):
            raise ValueError('planner job must be an absolute path')
        raw = Path(value)
        job = raw.resolve()
        if not raw.is_absolute() or raw != job:
            raise ValueError('planner job must be canonical and contain no symlinks')
        try:
            relative = job.relative_to(self.run_root)
        except ValueError:
            raise ValueError('planner job outside its deployment run root') from None
        if (len(relative.parts) != 3 or relative.parts[1] != 'continuous'
                or not re.fullmatch(r'[A-Za-z0-9_-]+', relative.parts[0])
                or not re.fullmatch(r'(warmup|cycle_[0-9]+)', relative.parts[2])):
            raise ValueError('invalid task-local planner job')
        for name in ('anchor.json', 'targets.json'):
            path = job / name
            if path.is_symlink() or not path.is_file() or path.resolve().parent != job:
                raise ValueError('planner input is not a task-local regular file: ' + name)
        output = job / 'ik.json'
        if output.is_symlink() or (output.exists() and not output.is_file()):
            raise ValueError('planner output is not a task-local regular file')
        return job

    def dispatch(self, request):
        if (not isinstance(request, dict) or request.get('schema') != SCHEMA
                or request.get('source') != str(self.source)
                or not isinstance(request.get('request_id'), str)):
            raise ValueError('planner request identity mismatch')
        if request.get('instance_id') not in (None, self.instance_id):
            raise RuntimeError('planner service restarted during task')
        self.check_assets()
        operation = request.get('op')
        if operation == 'info':
            return dict(assets=self.assets, preload_s=self.preload_s,
                        jobs_completed=self.jobs_completed, motor_commands_sent=0)
        if operation != 'solve':
            raise ValueError('unsupported pure planner operation')
        if type(request.get('coupled_gripper')) is not bool:
            raise ValueError('coupled_gripper must be boolean')
        job = self.checked_job(request.get('job'))
        argv = ['--solver', str(self.args.solver), '--anchor', str(job/'anchor.json'),
                '--trajectory', str(job/'targets.json'), '--output', str(job/'ik.json'),
                '--urdf', str(self.args.urdf), '--srdf', str(self.args.srdf),
                '--package-root', self.args.package_root, '--joint-config', str(self.args.joint_config),
                '--position-tolerance-m', str(self.args.position_tolerance_m),
                '--rotation-tolerance-rad', str(self.args.rotation_tolerance_rad)]
        if request['coupled_gripper']:
            argv.append('--coupled-gripper')
        began = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            self.replay.main(argv, runtime_cache=self.cache)
        self.check_assets()
        proof = json.loads((job/'ik.json').read_text())
        if proof.get('planner_runtime_cache_hit') is not True:
            raise RuntimeError('resident planner unexpectedly rebuilt its runtime')
        self.jobs_completed += 1
        return dict(job=str(job), planner_runtime_cache_hit=True,
                    solve_ms=(time.monotonic()-began)*1000, jobs_completed=self.jobs_completed)

    def reply(self, request):
        identity = dict(schema=SCHEMA, source=str(self.source), instance_id=self.instance_id,
                        request_id=request.get('request_id') if isinstance(request, dict) else None)
        try:
            return dict(identity, ok=True, **self.dispatch(request))
        except (Exception, SystemExit) as error:
            return dict(identity, ok=False, error=str(error), error_type=type(error).__name__)


def validate_owner_timeout(owner_stdin, owner_timeout_s):
    if (isinstance(owner_timeout_s, bool) or not isinstance(owner_timeout_s, (int, float))
            or not math.isfinite(owner_timeout_s) or owner_timeout_s < 0):
        raise ValueError('planner owner timeout must be finite and non-negative')
    if owner_timeout_s and not owner_stdin:
        raise ValueError('planner owner timeout requires --owner-stdin')
    return float(owner_timeout_s)


def serve(service, address, *, owner_stdin=False, owner_timeout_s=0,
          ready_callback=None, stop_check=lambda: False):
    """Serve synchronously: cache creation and every solve stay on one thread."""
    owner_timeout_s = validate_owner_timeout(owner_stdin, owner_timeout_s)
    address = Path(address)
    lock = address.with_suffix('.lock').open('a+')
    listener = None
    bound_inode = None
    owner_buffer = b''
    stop_reason = 'stop_requested'
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise BlockingIOError(error.errno,
                'another pure-compute planner still owns this release lock: '
                + str(address.with_suffix('.lock'))) from error
        # A stale same-release socket may remain after SIGKILL; never touch a
        # socket whose owning service still holds the stable lock inode.
        if address.exists():
            if not address.is_socket():
                raise RuntimeError('planner socket path contains a non-socket')
            address.unlink()
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(str(address)); os.chmod(address, 0o600)
        bound_inode = address.stat().st_ino
        listener.listen(8)
        if ready_callback:
            ready_callback()
        last_owner_heartbeat = time.monotonic()
        while not stop_check():
            readers = [listener]
            if owner_stdin:
                readers.append(sys.stdin.fileno())
            wait_s = .2
            if owner_timeout_s:
                wait_s = min(wait_s, max(0, owner_timeout_s -
                             (time.monotonic() - last_owner_heartbeat)))
            ready, _, _ = select.select(readers, [], [], wait_s)
            if owner_stdin and sys.stdin.fileno() in ready:
                data = os.read(sys.stdin.fileno(), 4096)
                if not data:
                    stop_reason = 'owner_stdin_closed'
                    return
                owner_buffer += data
                while b'\n' in owner_buffer:
                    command, _, owner_buffer = owner_buffer.partition(b'\n')
                    if command.strip() == b'STOP':
                        stop_reason = 'owner_stop'
                        return
                    if command.strip() == b'HEARTBEAT':
                        last_owner_heartbeat = time.monotonic()
                    else:
                        stop_reason = 'owner_protocol_error'
                        raise ValueError('invalid planner owner command')
                if len(owner_buffer) > 4096:
                    stop_reason = 'owner_protocol_error'
                    raise ValueError('planner owner command exceeds maximum length')
            # Process queued heartbeats before testing expiry: a long solve
            # must not discard an owner heartbeat already waiting in stdin.
            if owner_timeout_s and time.monotonic() - last_owner_heartbeat >= owner_timeout_s:
                stop_reason = 'owner_heartbeat_timeout'
                return
            if listener not in ready:
                continue
            connection, _ = listener.accept()
            with connection:
                connection.settimeout(2.0)
                try:
                    with connection.makefile('rb') as reader:
                        line = reader.readline(MAX_FRAME + 1)
                    if len(line) > MAX_FRAME or not line.endswith(b'\n'):
                        raise ValueError('invalid planner request frame')
                    request = json.loads(line)
                    reply = service.reply(request)
                    connection.sendall((json.dumps(reply, allow_nan=False)+'\n').encode())
                except (OSError, ValueError):
                    # Malformed or disconnected local clients cannot tear down
                    # the cache used by other tasks. No request is retried.
                    continue
    finally:
        if listener is not None:
            listener.close()
        if bound_inode is not None and address.exists() and address.stat().st_ino == bound_inode:
            address.unlink()
        lock.close()
        if owner_stdin and bound_inode is not None:
            print('FASTSTART_PLANNER_OWNER_STOP=' + json.dumps(dict(
                pid=os.getpid(), reason=stop_reason, owner_timeout_s=owner_timeout_s,
                motor_commands_sent=0)), flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--socket', type=Path)
    parser.add_argument('--owner-stdin', action='store_true')
    parser.add_argument('--owner-timeout-s', type=float, default=0,
                        help='Exit this pure-compute service after missing owner heartbeats; 0 disables the lease')
    args=parser.parse_args(argv)
    try:
        validate_owner_timeout(args.owner_stdin, args.owner_timeout_s)
    except ValueError as error:
        parser.error(str(error))
    stopped=False
    def stop(*_):
        nonlocal stopped
        stopped=True
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,stop)
    service=PlannerService(args.source,args.run_root)
    address=args.socket or socket_path(args.source)
    def ready():
        print('FASTSTART_PLANNER_READY='+json.dumps(dict(schema=SCHEMA,source=str(service.source),
            socket=str(address),pid=os.getpid(),instance_id=service.instance_id,
            preload_s=service.preload_s,static_asset_count=len(service.assets),motor_commands_sent=0)),flush=True)
    if not stopped:
        serve(service,address,owner_stdin=args.owner_stdin,owner_timeout_s=args.owner_timeout_s,
              ready_callback=ready,stop_check=lambda:stopped)
    print('FASTSTART_PLANNER_STOPPED='+json.dumps(dict(pid=os.getpid(),motor_commands_sent=0)),flush=True)

if __name__=='__main__':
    main()
