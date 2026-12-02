"""Require enabled collision protection, switch to position mode, and check stability."""
import json
import time
import uuid
from pathlib import Path

import agibot_gdk as g
from agibot_gdk import dds
import mc_msgs_pb.mc_service_pb2 as m
from genie_msgs_pb.msg.CommonRequest_pb2 import CommonRequest
from genie_msgs_pb.msg.CommonResponse_pb2 import CommonResponse

assert 'G2A0104C300331' in Path('/data/version/aid_info.yaml').read_text()
assert g.gdk_init()==g.GDKRes.kSuccess
report={'motion_calls':0,'status':'FAILED'}
try:
    node=dds.Node('agi1_reset_collision_precheck');qos=dds.GDKQoS();responses={}
    def receive(reply,*_):responses[reply.uuid]=reply
    sub_get=node.create_subscriber('/MotionControlService/GetCollisionDetectionConfig/response',m.GetCollisionDetectionConfigResponse,qos,receive)
    sub_set=node.create_subscriber('/MotionControlService/SetCollisionDetectionConfig/response',CommonResponse,qos,receive)
    get=node.create_publisher('/MotionControlService/GetCollisionDetectionConfig/request',CommonRequest,qos)
    set_pub=node.create_publisher('/MotionControlService/SetCollisionDetectionConfig/request',m.SetCollisionDetectionConfigRequest,qos)
    time.sleep(.5)
    def rpc(pub,request):
        request.uuid=str(uuid.uuid4());pub.publish(request);deadline=time.monotonic()+4
        while request.uuid not in responses:
            if time.monotonic()>deadline:raise TimeoutError('collision service response timeout')
            time.sleep(.01)
        reply=responses.pop(request.uuid)
        if int(reply.result)!=0:raise RuntimeError(str(reply))
        return reply
    def fields(c):
        return {k:getattr(c,k) for k in ('is_enable','sensitivity','enable_dynamic_threshold','checkout_time_out_ms')}
    before=rpc(get,CommonRequest()).config;report['before']=fields(before)
    print('BEFORE '+json.dumps(report['before']),flush=True)
    if not before.is_enable:
        request=m.SetCollisionDetectionConfigRequest()
        request.config.CopyFrom(before)
        request.config.is_enable=True
        rpc(set_pub,request)
    after=rpc(get,CommonRequest()).config
    report['after']=fields(after)
    assert report['after']==dict(report['before'],is_enable=True)
    robot=g.Robot();time.sleep(.5)
    initial=robot.get_motion_control_status()
    assert int(initial.mode)==1 and int(initial.error_code)==0 and not str(initial.error_msg)
    assert int(initial.control_mode) in (1,3)
    if int(initial.control_mode)==3:
        result=robot.set_control_mode(1)
        report['position_mode_result']=int(result)
        assert int(result)==0
    time.sleep(1)
    for i in range(100):
        state=robot.get_motion_control_status()
        record={k:int(getattr(state,k)) for k in ('mode','control_mode','error_code')};record['error_msg']=str(state.error_msg)
        report['controller']=record;report['static_samples']=i+1
        if (record['mode'],record['control_mode'],record['error_code'])!=(1,1,0) or record['error_msg'] or list(state.collision_pairs_1) or list(state.collision_pairs_2):raise RuntimeError('static collision/controller check failed')
        time.sleep(.1)
    report['status']='PASS_STATIC_10_SECONDS'
except BaseException as e:
    report['error']=repr(e)
    raise
finally:
    Path('/tmp/agi1_position_ready_result.json').write_text(json.dumps(report,indent=2)+'\n')
    print('COLLISION_READY '+json.dumps(report),flush=True)
    g.gdk_release()
