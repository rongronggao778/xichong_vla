"""Read-only FK, limits and sampled self-collision check. Never publishes commands."""
import json, math, time
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pinocchio as pin
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import agibot_gdk as gdk

URDF='/data/parameters/identify/urdf/G2_t2_crsB/G2_t2_crsB_omnipicker.urdf'
SRDF='/home/agi/app/share/genie_robot_description/srdf/G2_t2_crsB/G2_t2_crsB_omnipicker.srdf'
reference=json.loads(Path('/tmp/reset_execution_20260928_193530/reference.json').read_text())
POSE=reference['target_right_pose_xyzw']
assert 'G2A0104C300331' in Path('/data/version/aid_info.yaml').read_text()
assert gdk.gdk_init()==gdk.GDKRes.kSuccess
try:
 robot=gdk.Robot();time.sleep(2)
 status=robot.get_motion_control_status();joint=robot.get_joint_states();ends=robot.get_end_state()
 positions={s['name']:float(s['position']) for s in joint['states']}
 for side in ('left','right'):
  for n,s in zip(ends[side+'_end_state']['names'],ends[side+'_end_state']['end_states']): positions[n]=float(s['position'])
 assert (int(status.mode),int(status.control_mode),int(status.error_code))==(1,1,0),str(status)
 assert not str(status.error_msg) and not list(status.collision_pairs_1) and not list(status.collision_pairs_2)
 assert all(int(s['error_code'])==0 and abs(s['velocity'])<.01 for s in joint['states'])
 assert max(abs(positions[n]-v) for n,v in reference['target_joints'].items() if not n.startswith('idx6'))<.005,'nonright initial posture differs'
 motion={k:str(getattr(status,k)) for k in ('mode','control_mode','error_code','error_msg')}
 actual=status.frame_poses[list(status.frame_names).index('arm_r_end_link')]
 actual_xyz=[actual.position.x,actual.position.y,actual.position.z]
finally:gdk.gdk_release()
# All remaining operations are local geometry computations, disconnected from GDK.
model=pin.buildModelFromUrdf(URDF);q0=pin.neutral(model)
root=ET.parse(URDF).getroot();mimics={j.attrib['name']:j.find('mimic').attrib for j in root.findall('joint') if j.find('mimic') is not None}
unknown=[]
for i,name in enumerate(model.names):
 if not i: continue
 if name not in positions and name in mimics:
  m=mimics[name]
  if m['joint'] in positions:positions[name]=positions[m['joint']]*float(m.get('multiplier',1))+float(m.get('offset',0))
 if model.joints[i].nq==1 and name in positions:q0[model.joints[i].idx_q]=positions[name]
 else:unknown.append(str(name))
q1=q0.copy()
for name,value in reference['target_joints'].items():
 if name.startswith('idx6'):q1[model.joints[model.getJointId(name)].idx_q]=value
import yaml
limits_cfg=yaml.safe_load(Path('/home/agi/app/bin/motion-control/configuration/robot/G2_t2_crsB/model/right_arm.yaml').read_text())
for group in limits_cfg['joints']:
 for j in group:
  idx=model.joints[model.getJointId(j['name'])].idx_q
  lo,hi=j.get('position_ik',j['position'])
  assert all(lo<=q[idx]<=hi for q in (q0,q1)),j['name']
geom=pin.buildGeomFromUrdf(model,URDF,pin.GeometryType.COLLISION,package_dirs=['/home/agi/app/share','/home/agi/app/bin/motion-control/share'])
geom.addAllCollisionPairs();before=len(geom.collisionPairs)
pin.removeCollisionPairs(model,geom,SRDF)
data=model.createData();gd=geom.createData();base=model.getFrameId('base_link');eef=model.getFrameId('arm_r_end_link')
def pose(q):
 pin.framesForwardKinematics(model,data,q);T=data.oMf[base].inverse()*data.oMf[eef]
 return [*T.translation.tolist(),*pin.Quaternion(T.rotation).coeffs().tolist()]
a=pose(q0);b=pose(q1)
dot=abs(np.dot(b[3:],POSE[3:])/(np.linalg.norm(b[3:])*np.linalg.norm(POSE[3:])))
old_right_fk=b
solutions={}
b=pose(q1);dot=abs(np.dot(b[3:],POSE[3:])/(np.linalg.norm(b[3:])*np.linalg.norm(POSE[3:])))
new_joints={name:float(q1[model.joints[model.getJointId(name)].idx_q]) for name in reference['target_joints']}
limits=[];collisions=[];min_clearance=math.inf;closest=None;xyz=[]
steps=max(100,int(math.ceil(float(np.max(np.abs(q1-q0)))/.002)))
for k in range(steps+1):
 q=pin.interpolate(model,q0,q1,k/steps)
 bad=np.where((q<model.lowerPositionLimit-1e-8)|(q>model.upperPositionLimit+1e-8))[0]
 if len(bad) and len(limits)<5:limits.append({'fraction':k/steps,'q_indices':bad.tolist()})
 pin.computeCollisions(model,data,geom,gd,q,False)
 hits=[]
 for i,result in enumerate(gd.collisionResults):
  if result.isCollision():
   pair=geom.collisionPairs[i];hits.append([geom.geometryObjects[pair.first].name,geom.geometryObjects[pair.second].name])
 if hits and len(collisions)<8:collisions.append({'fraction':k/steps,'pairs':hits})
 pin.computeDistances(model,data,geom,gd,q)
 for i,result in enumerate(gd.distanceResults):
  if result.min_distance<min_clearance:
   min_clearance=float(result.min_distance);pair=geom.collisionPairs[i];closest={'fraction':k/steps,'pair':[geom.geometryObjects[pair.first].name,geom.geometryObjects[pair.second].name]}
 xyz.append(pose(q)[:3])
report={'urdf':URDF,'srdf':SRDF,'robot_id':'G2A0104C300331','target_joints':new_joints,'old_right_fk':old_right_fk,'ik_arm_joints':solutions,'motion_calls':0,'motion':motion,'unknown_model_joints':unknown,'model_nq':model.nq,'start_joint_positions':positions,'start_fk':a,'start_fk_error_m':math.dist(a[:3],actual_xyz),'target_fk':b,'saved_cartesian_target':POSE,'target_position_error_m':math.dist(b[:3],POSE[:3]),'target_rotation_error_deg':math.degrees(2*math.acos(min(1,dot))),'geometry_count':len(geom.geometryObjects),'pairs_before_srdf':before,'pairs_after_srdf':len(geom.collisionPairs),'samples':steps+1,'joint_limit_violations':limits,'self_collisions':collisions,'minimum_self_clearance_m':min_clearance,'closest_pair':closest,'eef_path_bounds':[np.min(xyz,axis=0).tolist(),np.max(xyz,axis=0).tolist()],'environment_checked':False,'scope':'sampled straight joint interpolation only; no environment/workpiece geometry, no continuous collision or dynamics proof'}
assert not unknown and not limits and not collisions, 'path check failed'
assert report['target_position_error_m']<.002 and report['target_rotation_error_deg']<.5, 'target FK mismatch'
report['segments']=int(np.ceil(max(abs(new_joints[n]-positions[n]) for n in new_joints)/.04))
Path('/tmp/reset_execution_20260928_193530/plan.json').write_text(json.dumps(report,indent=2,allow_nan=False))
print('PATH_CHECK '+json.dumps(report,allow_nan=False))
