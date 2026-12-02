#!/usr/bin/env python3
"""Robot-host pure-compute benchmark using recorded inputs; never opens GDK.

Run under the installed Pinocchio environment. Starts ONLY a planner cache
process, sends two recorded jobs from different task directories, compares the
first result with the old cold-cache algorithm, then stops its exact child.
"""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import select
import shutil
import subprocess
import sys
import time
import uuid


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--recorded-root',type=Path,required=True)
    parser.add_argument('--report',type=Path,required=True)
    args=parser.parse_args()
    source=args.source.resolve();run_root=source.parent.parent/'runs'
    sys.path.insert(0,str(source))
    from g2_faststart_planner_client import PlannerClient
    from g2_faststart_planner_service import PlannerService, MODEL, SRDF, CONFIG
    import replay_g2_joint_ik_offline as replay
    import numpy as np
    token=uuid.uuid4().hex[:12]
    jobs=[]
    for index,recorded in enumerate([args.recorded_root/'warmup',args.recorded_root/'cycle_0000']):
        job=run_root/f'offline_cache_{token}_{index}'/'continuous'/'warmup'
        job.mkdir(parents=True,exist_ok=False)
        for name in ['anchor.json','targets.json']:
            shutil.copy2(recorded/name,job/name)
        jobs.append(job)
    report=dict(status='RUNNING',scope='recorded_inputs_pure_compute_no_GDK',
                source=str(source),jobs=[str(x) for x in jobs],motor_commands_sent=0)
    process=None
    started=time.monotonic()
    try:
        process=subprocess.Popen([sys.executable,'-u',str(source/'g2_faststart_planner_service.py'),
            '--source',str(source),'--run-root',str(run_root),'--owner-stdin'],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
        startup=[];pending=b'';ready=None;deadline=time.monotonic()+90
        while True:
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise TimeoutError('pure planner preload timed out')
            readable,_,_=select.select([process.stdout],[],[],min(remaining,1))
            if not readable:
                if process.poll() is not None:raise RuntimeError('pure planner exited before ready: '+''.join(startup))
                continue
            data=os.read(process.stdout.fileno(),8192)
            if not data:raise RuntimeError('pure planner closed before ready: '+''.join(startup))
            pending+=data
            while b'\n' in pending:
                line,pending=pending.split(b'\n',1);line=line.decode(errors='replace');startup.append(line+'\n')
                if line.startswith('FASTSTART_PLANNER_READY='):
                    ready=json.loads(line.split('=',1)[1])
            if ready is not None:break
        report['startup']=ready;report['startup_wall_s']=time.monotonic()-started
        client=PlannerClient(source,timeout_s=30)
        report['info_before']=client.info()
        calls=[];proofs=[]
        for job in jobs:
            before=time.monotonic();result=client.solve(job,coupled_gripper=True)
            proof=json.loads((job/'ik.json').read_text());proofs.append(proof)
            calls.append(dict(wall_s=time.monotonic()-before,response=result,
                timing={k:v for k,v in proof.items() if k.endswith('_seconds') or k.endswith('_cache_hit')}))
        report['calls']=calls;report['info_after']=client.info()
        assert all(p['planner_runtime_cache_hit'] for p in proofs)
        assert report['info_before']['instance_id']==report['info_after']['instance_id']
        assert report['info_after']['jobs_completed']==2
        report['different_anchor_hashes']=proofs[0]['hashes']['anchor']!=proofs[1]['hashes']['anchor']
        # Use the baseline algorithm unchanged with an empty process-local cache.
        baseline_cache={};baselines=[];baseline_times=[]
        for job in jobs:
            baseline=job/'baseline.json';before=time.monotonic()
            with contextlib.redirect_stdout(io.StringIO()):
                replay.main(['--solver',str(source/'g2_joint_anchored_trajectory.py'),
                    '--anchor',str(job/'anchor.json'),'--trajectory',str(job/'targets.json'),
                    '--output',str(baseline),'--urdf',str(MODEL),'--srdf',str(SRDF),
                    '--package-root','/home/agi/app/share','--joint-config',str(CONFIG),
                    '--position-tolerance-m','0.0000001','--rotation-tolerance-rad','0.0000002',
                    '--coupled-gripper'],runtime_cache=baseline_cache)
            baseline_times.append(time.monotonic()-before)
            baselines.append(json.loads(baseline.read_text()))
        report['cold_baseline_wall_s']=baseline_times[0]
        report['baseline_job_times_s']=baseline_times
        # Timings and cache-hit booleans are expected to differ. All actual
        # joint trajectories and collision/precision outcomes must agree.
        def compare(left,right,path='proof'):
            if isinstance(left,dict):
                assert set(left)==set(right),path
                for key in left:compare(left[key],right[key],path+'.'+key)
            elif isinstance(left,list):
                assert len(left)==len(right),path
                for index,(a,b) in enumerate(zip(left,right)):compare(a,b,path+'.'+str(index))
            elif isinstance(left,(int,float)) and not isinstance(left,bool):
                assert np.isclose(left,right,rtol=1e-12,atol=1e-12),path
            else:assert left==right,path
        for baseline,proof in zip(baselines,proofs):
            semantic_keys=[key for key in baseline if not key.endswith('_seconds') and not key.endswith('_cache_hit')]
            compare({key:baseline[key] for key in semantic_keys},{key:proof[key] for key in semantic_keys})
        assert report['different_anchor_hashes']
        assert not any(name=='agibot_gdk' or name.startswith('agibot_gdk.') for name in sys.modules)
        report.update(status='PASS_RECORDED_PURE_PLANNER_CACHE',baseline_semantics_equal=True,
                      gdk_imported=False)
    except BaseException as error:
        report.update(status='FAILED',error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if process is not None:
            if process.poll() is None:
                try:
                    process.stdin.write('STOP\n');process.stdin.flush();process.stdin.close()
                    process.wait(timeout=10)
                except (BrokenPipeError,subprocess.TimeoutExpired):
                    process.terminate();process.wait(timeout=5)
            report['service_exit_code']=process.returncode
            report['service_final_output']=process.stdout.read()
        report['elapsed_s']=time.monotonic()-started
        args.report.parent.mkdir(parents=True,exist_ok=True)
        args.report.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps({k:v for k,v in report.items() if k not in ['info_before','info_after']},indent=2))

if __name__=='__main__':main()
