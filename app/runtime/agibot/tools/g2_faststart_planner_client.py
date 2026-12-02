"""Local IPC for the fast-start pure-compute planner (no GDK imports)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import socket
import uuid

SCHEMA = 'xichong_faststart_planner_v1'
MAX_FRAME = 1024 * 1024


def socket_path(source: Path) -> Path:
    identity = hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()[:16]
    return Path('/tmp') / f'xichong-faststart-{os.getuid()}-{identity}.sock'


class PlannerClient:
    def __init__(self, source, *, address=None, timeout_s=20.0):
        self.source = str(Path(source).resolve())
        self.address = str(address or socket_path(Path(source)))
        self.timeout_s = timeout_s
        self.instance_id = None

    def request(self, operation, **fields):
        request_id = uuid.uuid4().hex
        request = dict(schema=SCHEMA, source=self.source, op=operation,
                       request_id=request_id, instance_id=self.instance_id, **fields)
        payload = (json.dumps(request, allow_nan=False) + '\n').encode()
        if len(payload) > MAX_FRAME:
            raise ValueError('planner request too large')
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(self.timeout_s)
            connection.connect(self.address)
            connection.sendall(payload)
            with connection.makefile('rb') as reader:
                line = reader.readline(MAX_FRAME + 1)
        if not line.endswith(b'\n') or len(line) > MAX_FRAME:
            raise RuntimeError('invalid planner response frame')
        reply = json.loads(line)
        if (reply.get('schema') != SCHEMA or reply.get('source') != self.source
                or reply.get('request_id') != request_id
                or not isinstance(reply.get('instance_id'), str)):
            raise RuntimeError('planner response identity mismatch')
        if self.instance_id is not None and reply['instance_id'] != self.instance_id:
            raise RuntimeError('planner service restarted during task')
        if reply.get('ok') is not True:
            raise RuntimeError(reply.get('error', 'planner request failed'))
        self.instance_id = reply['instance_id']
        return reply

    def info(self):
        return self.request('info')

    def solve(self, job, *, coupled_gripper):
        return self.request('solve', job=str(Path(job).resolve()),
                            coupled_gripper=bool(coupled_gripper))
