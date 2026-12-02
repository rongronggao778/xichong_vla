"""Commissioning reset only. Requires fresh checked plan and independent watchdog."""
import sys,json,time,subprocess
import argparse
from pathlib import Path
import numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('stage',type=int)
parser.add_argument('--root',default='/tmp/agi1_guarded_reset_20260928')
parser.add_argument('--release',default='/home/agi/vla_ct/bridges/groot_n17_xichong_agi1/releases/699bfebfcc3a5a81')
parser.add_argument('--right-only',action='store_true')
parser.add_argument('--sender',action='store_true')
parser.add_argument('--watchdog',action='store_true')
args=parser.parse_args()
sys.path.insert(0,args.release)
from g2_groot_continuous import watchdog
from g2_groot_breakpoint_micro_test import atomic_write,SafeStopChannel
from g2_ptp_clock import PTPClock
from g2_groot_pinocchio_collision_check import set_named_positions,apply_mimic_feedback
ROOT=Path(args.root);stage=args.stage;RUN=ROOT/f'stage_{stage:02d}'
child_args=[str(stage),'--root',args.root,'--release',args.release]+(['--right-only'] if args.right_only else [])
if '--watchdog' in sys.argv:watchdog(RUN);raise SystemExit()
import agibot_gdk as g
assert 'G2A0104C300331' in Path('/data/version/aid_info.yaml').read_text()
clock=PTPClock();assert g.gdk_init()==g.GDKRes.kSuccess
if '--sender' in sys.argv:
 try:
  r=g.Robot();time.sleep(.8);atomic_write(RUN/'sender_ready','1')
  while not (RUN/'send').exists():time.sleep(.005)
  d=json.loads((RUN/'trajectory.json').read_text());s=r.get_motion_control_status();assert (int(s.mode),int(s.control_mode),int(s.error_code))==(1,1,0)
  assert not str(s.error_msg) and not list(s.collision_pairs_1) and not list(s.collision_pairs_2)
  j=r.get_joint_states();assert 0<=(clock.now_ns()-int(j['timestamp']))/1e9<.1
  assert max(abs(x['position']-d['initial'][x['name']]) for x in j['states'])<.001
  atomic_write(RUN/'submitting.json',json.dumps(dict(time_ns=clock.now_ns())))
  result=r.trajectory_tracking_control(clock.now_ns(),{},d['actions'],'base_link',d['duration'])
  atomic_write(RUN/'sender_result.json',json.dumps(dict(result=int(result))))
 except BaseException as e:atomic_write(RUN/'sender_result.json',json.dumps(dict(error=repr(e))))
 finally:g.gdk_release();clock.close()
 raise SystemExit()
RUN.mkdir(exist_ok=False);report=dict(status='STARTING',gripper_commands=0);sender=watch=None;armed=False;success=False;stopper=None
try:
 robot,tf=g.Robot(),g.TF();time.sleep(1.5)
 def read():
  s=robot.get_motion_control_status();assert (int(s.mode),int(s.control_mode),int(s.error_code))==(1,1,0),(int(s.mode),int(s.control_mode),str(s.error_msg))
  assert not str(s.error_msg) and not list(s.collision_pairs_1) and not list(s.collision_pairs_2),'controller alarm'
  j=robot.get_joint_states();assert 0<=(clock.now_ns()-int(j['timestamp']))/1e9<.1,'feedback stale';assert all(x['error_code']==0 for x in j['states'])
  assert max(abs(x['velocity']) for x in j['states'])<.05,'excess joint speed'
  return {x['name']:x['position'] for x in j['states']},int(j['timestamp'])
 cfg=robot.get_collision_detection_config();assert cfg.is_enabled and int(cfg.sensitivity)==3
 initial,stamp=read();plan=json.loads((ROOT/'plan.json').read_text())
 assert plan['robot_id']=='G2A0104C300331'
 assert not plan['self_collisions'] and not plan['joint_limit_violations']
 names=list(initial);start=np.array([plan['start_joint_positions'][n] for n in names]);end=np.array([plan['target_joints'][n] for n in names])
 if args.right_only:
  assert all(abs(plan['target_joints'][n]-plan['start_joint_positions'][n])<1e-9 for n in names if not n.startswith('idx6')),'right-only plan changes other joints'
 count=int(np.ceil(np.max(np.abs(end-start))/.04));assert 1<=stage<=count
 expected=start+(end-start)*(stage-1)/count
 assert np.max(np.abs(np.array([initial[n] for n in names])-expected))<.002,'unexpected starting pose'
 a=np.array([initial[n] for n in names]);b=start+(end-start)*stage/count
 assert np.max(np.abs(b-a))<.043
 held=robot.get_end_state();positions=dict(initial)
 for side in ('left','right'):
  e=held[side+'_end_state'];positions[e['names'][0]]=e['end_states'][0]['position']
 import pinocchio as pin
 urdf=Path('/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf');apply_mimic_feedback(urdf,positions)
 model,geom,_=pin.buildModelsFromUrdf(str(urdf),'/home/agi/app/share');geom.addAllCollisionPairs();pin.removeCollisionPairs(model,geom,'/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/G2_t2_crsB_omnipicker.srdf',False);data=model.createData();gd=geom.createData();q=pin.neutral(model);set_named_positions(model,q,positions)
 for t in np.linspace(0,1,201):
  set_named_positions(model,q,dict(zip(names,a+t*(b-a))));assert np.all(q>=model.lowerPositionLimit-1e-9) and np.all(q<=model.upperPositionLimit+1e-9)
  pin.computeCollisions(model,data,geom,gd,q,False);assert not any(x.isCollision() for x in gd.collisionResults),'self collision'
 groups=dict(waist=[f'idx0{i}_body_joint{i}' for i in range(1,6)],head=['idx11_head_joint1','idx12_head_joint2','idx13_head_joint3'],left_arm=[f'idx2{i}_arm_l_joint{i}' for i in range(1,8)],right_arm=[f'idx6{i}_arm_r_joint{i}' for i in range(1,8)])
 if args.right_only:groups={'right_arm':groups['right_arm']}
 actions=[]
 for t in np.linspace(0,1,201)[1:]:
  u=10*t**3-15*t**4+6*t**5;v=dict(zip(names,a+u*(b-a)));actions.append({group:dict(control_type='ABS_JOINT',action_data=[float(v[n]) for n in ns]) for group,ns in groups.items()})
 duration=4.;(RUN/'trajectory.json').write_text(json.dumps(dict(initial=initial,actions=actions,duration=duration)))
 current,_=read();assert max(abs(current[n]-initial[n]) for n in names)<.001
 sender=subprocess.Popen([sys.executable,__file__,*child_args,'--sender']);stopper=SafeStopChannel();watch=subprocess.Popen([sys.executable,__file__,*child_args,'--watchdog'])
 deadline=time.monotonic()+6
 while not (RUN/'sender_ready').exists() or not (RUN/'watchdog_ready.json').exists():assert time.monotonic()<deadline;time.sleep(.01)
 execution_deadline=time.monotonic_ns()+12_000_000_000
 def tick():
  current,stamp=read();assert not (RUN/'watchdog_result.json').exists(),'watchdog stopped'
  atomic_write(RUN/'guard.json',json.dumps(dict(heartbeat_ns=time.monotonic_ns(),deadline_ns=execution_deadline,sequence=0)))
  return current,stamp
 tick();atomic_write(RUN/'watchdog_armed','1');armed=True;atomic_write(RUN/'send','1');start=time.monotonic();stable=0;previous=0;samples=[]
 while True:
  current,stamp=tick();v=np.array([current[n] for n in names]);assert np.all(v>=np.minimum(a,b)-.004) and np.all(v<=np.maximum(a,b)+.004),'joint path bounds'
  ends=robot.get_end_state();assert all(abs(ends[s+'_end_state']['end_states'][0]['position']-held[s+'_end_state']['end_states'][0]['position'])<.01 for s in ('left','right'))
  f=RUN/'sender_result.json';response=json.loads(f.read_text()) if f.exists() else {}
  if response:assert response.get('result')==0,response
  err=float(np.max(np.abs(v-b)));samples.append(dict(elapsed=time.monotonic()-start,max_error_rad=err))
  stable=stable+1 if stamp>previous and err<.0008 and time.monotonic()-start>=duration and response.get('result')==0 else 0;previous=stamp
  if stable>=5:break
  time.sleep(.02)
 def pose(link):
  t=tf.get_tf_from_base_link(link);return [t.translation.x,t.translation.y,t.translation.z,t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w]
 report.update(status='PASS_RESET_SEGMENT',stage=stage,segments=count,final_joints=current,max_joint_error_deg=err*180/np.pi,right_pose=pose('arm_r_end_link'),left_pose=pose('arm_l_end_link'),samples=samples)
 success=True;atomic_write(RUN/'done','1')
except BaseException as e:
 report.update(status='FAILED',error=repr(e),last_joints=locals().get('current'),samples=locals().get('samples',[]))
 if armed and stopper:report['safe_stop']=stopper.safe_stop()
 raise
finally:
 if sender and sender.poll() is None:sender.terminate();sender.wait(timeout=5)
 if not armed or success:atomic_write(RUN/'done','1')
 if watch:
  try:watch.wait(timeout=5)
  except subprocess.TimeoutExpired:watch.terminate()
 (RUN/'result.json').write_text(json.dumps(report,indent=2));print('RESULT='+json.dumps({k:v for k,v in report.items() if k not in ['samples','final_joints']}),flush=True)
 if stopper:stopper.close()
 g.gdk_release();clock.close()
