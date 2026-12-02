"""Pure-compute cache and local IPC tests; no GDK, GPU or robot connection."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'runtime/agibot/tools'),str(HERE/'runtime/agibot/robot')]
from g2_faststart_planner_client import PlannerClient, SCHEMA, socket_path
from g2_faststart_planner_service import PlannerService, serve


class FakeReplay:
    def __init__(self):
        self.loads=0; self.calls=[]
    def _load_runtime(self,args,cache):
        self.loads+=1
        cache.update(value={'collision':object(),'mesh_paths':[]}, owner=threading.get_ident())
        return cache['value'],False
    def main(self,argv,*,runtime_cache):
        assert runtime_cache['owner']==threading.get_ident()
        arg=lambda name:Path(argv[argv.index(name)+1])
        anchor=json.loads(arg('--anchor').read_text())
        target=json.loads(arg('--trajectory').read_text())
        self.calls.append((anchor,target,id(runtime_cache)))
        arg('--output').write_text(json.dumps(dict(planner_runtime_cache_hit=True,
            pose=anchor['pose'],target=target['trajectory'],motor_commands_sent=0)))


class PlannerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'deployment';self.source=self.root/'releases'/'newrelease'
        self.source.mkdir(parents=True);self.runs=self.root/'runs';self.runs.mkdir()
        for name in ['g2_joint_anchored_trajectory.py','continuous_profile.json','robot.urdf','robot.srdf','joints.yaml']:
            (self.source/name).write_text(name)
        self.replay=FakeReplay()
    def service(self):
        return PlannerService(self.source,self.runs,replay=self.replay,
            model=self.source/'robot.urdf',srdf=self.source/'robot.srdf',joint_config=self.source/'joints.yaml')
    def job(self,task,value):
        p=self.runs/task/'continuous'/'warmup';p.mkdir(parents=True)
        (p/'anchor.json').write_text(json.dumps({'pose':value}))
        (p/'targets.json').write_text(json.dumps({'trajectory':[value]}))
        return p
    def request(self,service,**fields):
        return service.reply(dict(schema=SCHEMA,source=str(self.source),request_id='test',
                                 instance_id=service.instance_id,**fields))
    def test_two_tasks_reuse_static_cache_but_recompute_new_anchor_and_target(self):
        service=self.service();one=self.job('one',[1,2,3]);two=self.job('two',[4,5,6])
        for p in [one,two]:
            response=self.request(service,op='solve',job=str(p),coupled_gripper=True)
            self.assertTrue(response['ok'],response)
        self.assertEqual(self.replay.loads,1)
        self.assertEqual(len(self.replay.calls),2)
        self.assertNotEqual(self.replay.calls[0][0],self.replay.calls[1][0])
        self.assertEqual(self.replay.calls[0][2],self.replay.calls[1][2])
        self.assertEqual(json.loads((two/'ik.json').read_text())['pose'],[4,5,6])
    def test_static_asset_mutation_rejects_new_task(self):
        service=self.service();p=self.job('one',[1]);(self.source/'continuous_profile.json').write_text('changed')
        response=self.request(service,op='solve',job=str(p),coupled_gripper=True)
        self.assertFalse(response['ok']);self.assertIn('static asset changed',response['error'])
        self.assertEqual(self.replay.calls,[])
    def test_wrong_source_or_restarted_instance_rejected(self):
        service=self.service()
        for change in [{'source':'/different-release'},{'instance_id':'previous-process'}]:
            request=dict(schema=SCHEMA,source=str(self.source),request_id='a',instance_id=service.instance_id,op='info',**{})
            request.update(change);self.assertFalse(service.reply(request)['ok'])
    def test_paths_outside_run_root_or_invalid_job_rejected(self):
        service=self.service()
        for job in [str(self.source),str(self.runs/'one'/'arbitrary'),'/tmp']:
            response=self.request(service,op='solve',job=job,coupled_gripper=True)
            self.assertFalse(response['ok'])
        self.assertEqual(self.replay.calls,[])
    def test_symlink_input_and_output_rejected(self):
        service=self.service();p=self.job('one',[1])
        (p/'ik.json').symlink_to(self.source/'continuous_profile.json')
        self.assertFalse(self.request(service,op='solve',job=str(p),coupled_gripper=True)['ok'])
        (p/'ik.json').unlink();(p/'anchor.json').unlink()
        (p/'anchor.json').symlink_to(self.source/'continuous_profile.json')
        self.assertFalse(self.request(service,op='solve',job=str(p),coupled_gripper=True)['ok'])
    def test_commands_cannot_request_motion(self):
        service=self.service()
        for op in ['arm_session','submit_window','stop','shutdown','execute']:
            self.assertFalse(self.request(service,op=op)['ok'])
        self.assertEqual(self.replay.calls,[])
    def test_foreign_deployment_root_rejected(self):
        with self.assertRaisesRegex(ValueError,'one isolated release'):
            PlannerService(self.source,self.root/'foreign',replay=self.replay)
    def test_default_socket_is_short_and_release_specific(self):
        a=socket_path(self.source);b=socket_path(self.source.parent/'other')
        self.assertNotEqual(a,b);self.assertLess(len(str(a).encode()),108)
    def test_socket_transport_two_tasks_same_thread_cache_and_cleanup(self):
        ready=threading.Event();stop=threading.Event();errors=[]
        address=Path(self.temp.name)/'service.sock'
        def run():
            try:serve(self.service(),address,ready_callback=ready.set,stop_check=stop.is_set)
            except BaseException as error:errors.append(error);ready.set()
        thread=threading.Thread(target=run);thread.start()
        self.addCleanup(lambda: (stop.set(),thread.join(timeout=3)))
        self.assertTrue(ready.wait(3));self.assertFalse(errors)
        self.assertEqual(address.stat().st_mode&0o777,0o600)
        client=PlannerClient(self.source,address=address)
        info=client.info();self.assertEqual(info['motor_commands_sent'],0)
        for name,value in [('first',[1,2]),('second',[3,4])]:
            reply=client.solve(self.job(name,value),coupled_gripper=True)
            self.assertTrue(reply['planner_runtime_cache_hit'])
        self.assertEqual(client.info()['jobs_completed'],2)
        stop.set();thread.join(timeout=3)
        self.assertFalse(thread.is_alive());self.assertFalse(errors);self.assertFalse(address.exists())
        self.assertEqual(self.replay.loads,1)
    def test_second_server_cannot_replace_active_socket(self):
        address=Path(self.temp.name)/'service.sock';ready=threading.Event();stop=threading.Event()
        t=threading.Thread(target=lambda:serve(self.service(),address,ready_callback=ready.set,stop_check=stop.is_set))
        t.start();self.addCleanup(lambda:(stop.set(),t.join(3)));self.assertTrue(ready.wait(3))
        inode=address.stat().st_ino
        with self.assertRaises(BlockingIOError):serve(self.service(),address)
        self.assertEqual(address.stat().st_ino,inode)
        self.assertEqual(PlannerClient(self.source,address=address).info()['motor_commands_sent'],0)

    def test_owner_stop_and_disconnect_exit_without_leaving_socket(self):
        for command in ['STOP\n',None]:
            address=Path(self.temp.name)/('owner_stop.sock' if command else 'owner_eof.sock')
            code='''
import sys
from pathlib import Path
from test_faststart_planner_offline import FakeReplay, PlannerService, serve
source,runs,address=map(Path,sys.argv[1:])
service=PlannerService(source,runs,replay=FakeReplay(),model=source/'robot.urdf',srdf=source/'robot.srdf',joint_config=source/'joints.yaml')
serve(service,address,owner_stdin=True,ready_callback=lambda:print('READY',flush=True))
'''
            child=subprocess.Popen([sys.executable,'-u','-c',code,str(self.source),str(self.runs),str(address)],
                cwd=HERE,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            self.addCleanup(lambda p=child:p.poll() is None and p.kill())
            self.assertEqual(child.stdout.readline().strip(),'READY')
            if command:
                child.stdin.write(command);child.stdin.flush()
            child.stdin.close();child.wait(timeout=3)
            errors=child.stderr.read();child.stdout.close();child.stderr.close()
            self.assertEqual(child.returncode,0,errors)
            self.assertFalse(address.exists())


if __name__=='__main__':unittest.main(verbosity=2)
