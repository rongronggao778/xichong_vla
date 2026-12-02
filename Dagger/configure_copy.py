"""Mechanical isolation confined to AGI1 trial directory."""
from pathlib import Path
import json
root=Path('/home/minth/xichong_agi1_model_1030_faststart_test/Dagger')
assert root.is_dir() and root.name=='Dagger'
for p in root.rglob('*'):
    if not p.is_file() or p.is_symlink() or p.name=='configure_copy.py': continue
    if p.suffix not in ('.py','.sh','.json'): continue
    if any(x in p.relative_to(root).parts for x in ('cache','backups','__pycache__','mqtt_tasks','validation')): continue
    old=p.read_text()
    new=old.replace('/home/minth/xichong_agi1_model_1030_faststart_test/app',str(root))
    new=new.replace('faststart_20261104','dagger_agi1_20261201')
    new=new.replace('/wxf/agi1/xichong-faststart/','/wxf/agi1/xichong-dagger/')
    if new!=old: p.write_text(new)
cfg=root/'config.json'; value=json.loads(cfg.read_text())
value.update(robot_ssh='agi@10.42.1.101',
    robot_deploy_root='/data/wxf/vla_runtime/dagger_agi1/bridges/groot_n17_xichong_agi1',
    policy_port=15567, observation_tunnel_port=19179, executor_tunnel_port=19279)
cfg.write_text(json.dumps(value,indent=2)+'\n')
print('ISOLATED_COPY_CONFIGURED')
