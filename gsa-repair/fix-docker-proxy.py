#!/usr/bin/env python3
"""Back up Docker proxy settings and allow direct access to GSA's registry."""
import datetime
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

if os.geteuid() != 0:
    sys.exit('请用 sudo python3 运行此脚本。')

def run(*args):
    return subprocess.check_output(args, text=True).strip()

if run('docker', 'ps', '-q'):
    sys.exit('检测到运行中的容器，未修改配置。请先确认容器可以停止。')

config = Path('/etc/systemd/system/docker.service.d/http-proxy.conf')
original = config.read_text()
match = re.search(r'^Environment="NO_PROXY=([^"\n]*)"$', original, re.M)
if not match:
    sys.exit('NO_PROXY 配置格式与检查时不同，未修改配置。')
entries = match.group(1).split(',')
# Covers the registry, its authentication endpoint, and Alibaba image storage.
if 'aliyuncs.com' not in entries:
    entries.append('aliyuncs.com')
updated = original[:match.start()] + 'Environment="NO_PROXY=' + ','.join(entries) + '"' + original[match.end():]
backup = config.with_name(config.name + '.backup-' + datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
shutil.copy2(config, backup)
print('原配置备份：', backup, flush=True)
try:
    config.write_text(updated)
    subprocess.run(['systemctl', 'daemon-reload'], check=True)
    subprocess.run(['systemctl', 'restart', 'docker'], check=True)
    print(run('docker', 'info', '--format', 'NO_PROXY={{.NoProxy}}'))
except Exception:
    shutil.copy2(backup, config)
    subprocess.run(['systemctl', 'daemon-reload'])
    subprocess.run(['systemctl', 'restart', 'docker'])
    raise
print('配置已生效。请在 GSA 中重新点击“开始建图”。')
