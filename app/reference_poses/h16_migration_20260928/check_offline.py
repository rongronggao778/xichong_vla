import sys,json,time,contextlib,io
from pathlib import Path
source=Path('/home/agi/vla_ct/bridges/groot_n17_xichong_agi1/releases/dfafd27cdb13e935')
sys.path.insert(0,str(source))
import replay_g2_joint_ik_offline as replay
from g2_continuous_contract import retime,RIGHT_JOINTS
import yaml
root=Path('/tmp/agi1_h16_replay_20260928');cfg=json.loads((source/'continuous_profile.json').read_text());cache={};rows=[]
jc=Path('/home/agi/app/bin/motion-control/configuration/robot/G2_t2_crsB/model/right_arm.yaml');limits=yaml.safe_load(jc.read_text())
for job in sorted(root.glob('cycle_*')):
 began=time.monotonic();r={'cycle':job.name,'motion_commands':0}
 try:
  with contextlib.redirect_stdout(io.StringIO()):
   replay.main(['--solver',str(source/'g2_joint_anchored_trajectory.py'),'--anchor',str(job/'anchor.json'),'--trajectory',str(job/'targets.json'),'--output',str(job/'ik.json'),'--urdf','/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf','--srdf','/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/G2_t2_crsB_omnipicker.srdf','--package-root','/home/agi/app/share','--joint-config',str(jc),'--position-tolerance-m','0.0000001','--rotation-tolerance-rad','0.0000002','--coupled-gripper'],collision_cache=cache)
  proof=json.loads((job/'ik.json').read_text());a=json.loads((job/'anchor.json').read_text());q={j['name']:j['position'] for j in a['joints']['states']}
  r.update(proof_status=proof['status'],collision_pairs=proof['collision_pairs'],checked=proof['joint_path_samples_checked'])
  assert r['collision_pairs']==392 and r['checked']==1408
  r['timing']=retime(proof['trajectory']['points'],[q[n] for n in RIGHT_JOINTS],limits,16,cfg);r['status']='PASS_OFFLINE_H16'
 except (Exception,SystemExit) as e:r.update(status='REJECTED',error=str(e))
 r['planning_ms']=(time.monotonic()-began)*1000;rows.append(r);print(json.dumps(r),flush=True)
(root/'offline_report.json').write_text(json.dumps(rows,indent=2))
