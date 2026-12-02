"""Read arbitration ONLY. No Robot object, publisher, mode changes or motion."""
import json
import time
from dagger_takeover import message_class

def main():
    import agibot_gdk as g
    from agibot_gdk import dds
    cls = message_class()
    if g.gdk_init() != g.GDKRes.kSuccess:
        raise RuntimeError('GDK initialization failed')
    frames = []
    try:
        node = dds.Node('dagger_readonly_arbitration_probe')
        def receive(message, *_):
            status = message.status
            frames.append({'recv_monotonic_ns': time.monotonic_ns(),
                'status': int(status.value if hasattr(status, 'value') else status),
                'source_timestamp_raw': int(message.timestamp)})
        subscription = node.create_subscriber('/arbitrator/action_src', cls,
                                               dds.GDKQoS(), receive)
        if subscription is None: raise RuntimeError('subscription failed')
        time.sleep(10)
        gaps = [(b['recv_monotonic_ns']-a['recv_monotonic_ns'])/1e6
                for a,b in zip(frames, frames[1:])]
        print('DAGGER_READONLY_PROBE=' + json.dumps({
            'schema': cls.DESCRIPTOR.full_name, 'count': len(frames),
            'max_receive_gap_ms': max(gaps) if gaps else None,
            'first': frames[:2], 'last': frames[-2:],
            'robot_commands_sent': 0}))
    finally:
        g.gdk_release()

if __name__ == '__main__': main()
