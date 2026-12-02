import sys,json,time
from pathlib import Path
sys.path.insert(0,'/home/agi/vla_ct/bridges/groot_n17_xichong_agi1/releases/eff77485f63f9fca')
import agibot_gdk as g
from g2_groot_right_observation_bridge import G2RightObservationSource
from g2_collision_config_reader import MonitoredRobot
from g2_groot_continuous import monitored_validation
from g2_continuous_contract import StationaryHold,scene_scores
from g2_groot_live_observation_client import _snapshot_from_packet
from g2_groot_single_step_test import save
from g2_ptp_clock import PTPClock
assert 'G2A0104C300331' in Path('/data/version/aid_info.yaml').read_text()
assert g.gdk_init()==g.GDKRes.kSuccess
r=source=clock=None;report=dict(status='FAILED',motion_commands=0,controller_resets=0)
try:
 r=MonitoredRobot(g.Robot());tf=g.TF();clock=PTPClock();source=G2RightObservationSource(g,1000,50,50,98,'idx71_gripper_r_inner_joint1','native_radians');time.sleep(1)
 hold=StationaryHold(300);gaps=[];durations=[];previous=None;image_pairs=0;states=set();pose0=None;max_drift=0
 def tick():
  global previous,pose0,max_drift
  began=time.monotonic_ns()
  if previous is not None:gaps.append((began-previous)/1e6)
  previous=began
  state=r.get_motion_control_status();states.add(int(state.mode));assert int(state.mode)==0 and int(state.error_code)==0 and not str(state.error_msg)
  cfg=r.get_collision_detection_config();assert cfg.is_enabled and cfg.sensitivity==3
  joints=r.get_joint_states();ends=r.get_end_state();pose=tf.get_tf_from_base_link('arm_r_end_link');stamp=int(tf.get_latest_timestamp('arm_r_end_link'))
  assert 0<=(clock.now_ns()-stamp)/1e9<.1 and 0<=(clock.now_ns()-int(joints['timestamp']))/1e9<.1
  assert max(abs(j['velocity']) for j in joints['states'])<.01
  positions={j['name']:j['position'] for j in joints['states']}
  if pose0 is None:pose0=positions
  max_drift=max(max_drift,max(abs(v-pose0[k]) for k,v in positions.items()));assert max_drift<.001
  hold.observe(stamp,time.monotonic_ns());save(Path('/tmp/agi1_readonly_cadence_heartbeat.json'),dict(heartbeat_ns=time.monotonic_ns(),diagnostic_only=True))
  durations.append((time.monotonic_ns()-began)/1e6)
 def image_work():
  a=_snapshot_from_packet(*source.snapshot());b=_snapshot_from_packet(*source.snapshot())
  for name in ('head_color_rgb','hand_right_rgb'):scene_scores(getattr(a,name),getattr(b,name))
 started=time.monotonic()
 while time.monotonic()-started<30:
  monitored_validation(image_work,tick,6);image_pairs+=1;tick()
 report.update(status='PASS_READ_ONLY_CADENCE',elapsed_s=time.monotonic()-started,ticks=len(durations),image_pairs=image_pairs,max_tick_gap_ms=max(gaps),max_tick_duration_ms=max(durations),max_joint_drift_rad=max_drift,controller_modes=sorted(states),hold_max_gap_ms=hold.max_gap_ns/1e6)
except BaseException as e:report.update(error=repr(e));raise
finally:
 print('CADENCE '+json.dumps(report),flush=True);Path('/tmp/agi1_cadence_probe_result.json').write_text(json.dumps(report,indent=2))
 if source:source.robot.close_monitor();source.clock.close()
 if r:r.close_monitor()
 if clock:clock.close()
 g.gdk_release()
