"""Read-only static effort/gravity comparison; not a calibration or collision verdict."""
import json,time,math
from pathlib import Path
import numpy as np
import pinocchio as pin
import agibot_gdk as g
from agibot_gdk import dds
from genie_msgs_pb.msg.JointState_pb2 import JointState
from google.protobuf.json_format import MessageToDict

assert g.gdk_init()==g.GDKRes.kSuccess
report={'motion_commands':0,'calibration_commands':0}
try:
 robot=g.Robot();node=dds.Node('agi1_static_torque_diagnosis');messages={}
 def callback(msg,*_):messages['hal']=MessageToDict(msg,preserving_proto_field_name=True)
 sub=node.create_subscriber('/hal/joint_state',JointState,dds.GDKQoS(),callback)
 time.sleep(1.5);samples=[]
 for _ in range(100):
  s=robot.get_motion_control_status();j=robot.get_joint_states()
  samples.append(j)
  time.sleep(.02)
 report['controller']={k:str(getattr(s,k)) for k in ('mode','control_mode','error_code','error_msg')}
 report['hal_sample']=messages.get('hal');report['joints_first']=samples[0];report['joints_last']=samples[-1]
 report['wrenches']={}
 for name,w in zip(s.frame_names,s.wrenches):
  if name in ('arm_l_end_link','arm_r_end_link'):report['wrenches'][name]={'force_xyz':[w.force.x,w.force.y,w.force.z],'torque_xyz':[w.torque.x,w.torque.y,w.torque.z]}
 model=pin.buildModelFromUrdf('/data/parameters/identify/urdf/G2_t2_crsB/model.urdf');data=model.createData();q=pin.neutral(model)
 states={x['name']:x for x in samples[-1]['states']}
 for i,name in enumerate(model.names):
  if i and name in states and model.joints[i].nq==1:q[model.joints[i].idx_q]=states[name]['position']
 gravity=pin.computeGeneralizedGravity(model,data,q)
 rows=[]
 for name,state in states.items():
  if 'arm_' not in name:continue
  i=model.getJointId(name);expected=float(gravity[model.joints[i].idx_v]);values=[next(x['effort'] for x in sample['states'] if x['name']==name) for sample in samples]
  rows.append({'name':name,'effort_mean':float(np.mean(values)),'effort_std':float(np.std(values)),'model_gravity_torque':expected,'effort_minus_model_gravity':float(np.mean(values)-expected),'motor_current':state['motor_current']})
 report['comparison']=rows
 report['limitation']='URDF gravity comparison only: not the controller observer residual. Wheel and unobserved gripper joints at neutral; no proof of correct inertial calibration.'
 print('DIAGNOSIS '+json.dumps(report,allow_nan=False))
finally:g.gdk_release()
