"""Read-only commissioning reset verification."""
import json, math, time
from pathlib import Path
import agibot_gdk as g
from scipy.spatial.transform import Rotation
import numpy as np
assert 'G2A0104C300331' in Path('/data/version/aid_info.yaml').read_text()
assert g.gdk_init()==g.GDKRes.kSuccess
report={'status':'FAILED','motion_commands':0}
try:
    robot=g.Robot();tf=g.TF();time.sleep(1)
    target=json.loads(Path('/tmp/reset_execution_20260928_193530/reference.json').read_text())
    plan=json.loads(Path('/tmp/reset_execution_20260928_193530/plan.json').read_text())
    checks=[]
    for i in range(100):
        s=robot.get_motion_control_status()
        assert (int(s.mode),int(s.control_mode),int(s.error_code))==(1,1,0)
        assert not str(s.error_msg) and not list(s.collision_pairs_1) and not list(s.collision_pairs_2)
        joints=robot.get_joint_states()
        assert all(int(x['error_code'])==0 for x in joints['states'])
        assert max(abs(x['velocity']) for x in joints['states'])<.01
        err=max(abs(x['position']-plan['target_joints'][x['name']]) for x in joints['states'])
        assert err<.001
        checks.append(err)
        time.sleep(.1)
    cfg=robot.get_collision_detection_config()
    assert cfg.is_enabled and int(cfg.sensitivity)==3
    report.update(collision_enabled=bool(cfg.is_enabled),mode=int(s.mode),control_mode=int(s.control_mode),error_msg=str(s.error_msg),stable_seconds=10,max_joint_error_deg=math.degrees(max(checks)),final_joints=joints)
    for side,link in [('left','arm_l_end_link'),('right','arm_r_end_link')]:
        t=tf.get_tf_from_base_link(link)
        p=[t.translation.x,t.translation.y,t.translation.z,t.rotation.x,t.rotation.y,t.rotation.z,t.rotation.w]
        wanted=target['target_'+side+'_pose_xyzw']
        distance=math.dist(p[:3],wanted[:3]);angle=(Rotation.from_quat(wanted[3:]).inv()*Rotation.from_quat(p[3:])).magnitude()*180/math.pi
        report[side]={'pose_xyzw':p,'position_error_mm':1000*distance,'rotation_error_deg':angle}
        assert distance<.002 and angle<.5,(side,distance,angle)
    report['status']='PASS_INITIAL_POSE'
except BaseException as e:
    report['error']=repr(e)
    raise
finally:
    Path('/tmp/reset_execution_20260928_193530/final_verification.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='final_joints'}),flush=True)
    g.gdk_release()
