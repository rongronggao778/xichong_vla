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
reference=json.loads(Path('/tmp/agi1_reset_reference.json').read_text())
POSE=reference['target_right_pose_xyzw']
assert 'G2A0104C300331' in Path('/data/version/aid_info.yaml').read_text()
assert gdk.gdk_init()==gdk.GDKRes.kSuccess
try:
 robot=gdk.Robot();time.sleep(2)
 status=robot.get_motion_control_status();joint=robot.get_joint_states();ends=robot.get_end_state()
 positions={s['name']:float(s['position']) for s in joint['states']}
 for side in ('left','right'):
  for n,s in zip(ends[side+'_end_state']['names'],ends[side+'_end_state']['end_states']): positions[n]=float(s['position'])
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
for name,value in reference['target_joints'].items():q1[model.joints[model.getJointId(name)].idx_q]=value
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
for side,prefix,key in [('left','idx2','target_left_pose_xyzw'),('right','idx6','target_right_pose_xyzw')]:
 frame=model.getFrameId('arm_l_end_link' if side=='left' else 'arm_r_end_link')
 ids=[model.joints[model.getJointId(f'{prefix}{i}_arm_{"l" if side=="left" else "r"}_joint{i}')].idx_q for i in range(1,8)]
 wanted=reference[key];rotation=Rotation.from_quat(wanted[3:])
 def residual(x):
  q=q1.copy();q[ids]=x;pin.framesForwardKinematics(model,data,q)
  T=data.oMf[base].inverse()*data.oMf[frame]
  return np.r_[T.translation-np.array(wanted[:3]),(rotation.inv()*Rotation.from_matrix(T.rotation)).as_rotvec()]
 candidates=[]
 for seed in (q0[ids],q1[ids]):
  r=least_squares(residual,seed,bounds=(model.lowerPositionLimit[ids]+1e-6,model.upperPositionLimit[ids]-1e-6),max_nfev=1000,gtol=1e-12,ftol=1e-12,xtol=1e-12)
  if np.linalg.norm(residual(r.x)[:3])<.0002 and np.linalg.norm(residual(r.x)[3:])<.001:candidates.append(r.x)
 if not candidates:raise RuntimeError('No accurate IK for '+side)
 x=min(candidates,key=lambda x:np.linalg.norm(x-q0[ids]));q1[ids]=x;solutions[side]=x.tolist()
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
print('PATH_CHECK '+json.dumps(report,allow_nan=False))
