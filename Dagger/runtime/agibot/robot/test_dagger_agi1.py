import multiprocessing as mp
import unittest
from dagger_agi1 import SharedFence, CheckedFence
from dagger_takeover import TakeoverBlocked, TakeoverGate


def attempt(fence, output):
    try:
        fence.call(lambda: output.put('WRITE'))
    except TakeoverBlocked:
        output.put('BLOCKED')


class SharedTests(unittest.TestCase):
    def setUp(self):
        self.ctx = mp.get_context('spawn')
        self.stop = self.ctx.Event()
        self.fence = SharedFence(self.ctx.RLock(), self.ctx.Event(), self.stop)

    def test_spawn_child_sees_takeover(self):
        self.fence.block()
        output = self.ctx.Queue()
        child = self.ctx.Process(target=attempt, args=(self.fence, output))
        child.start(); child.join(5)
        self.assertEqual(child.exitcode, 0)
        self.assertEqual(output.get(timeout=1), 'BLOCKED')

    def test_stop_alone_also_prevents_future_sdk_write(self):
        self.stop.set()
        with self.assertRaises(TakeoverBlocked): self.fence.call(lambda: self.fail('write'))

    def test_no_late_unblock(self):
        self.fence.call(lambda: None)
        self.fence.block(); self.stop.clear()
        with self.assertRaises(TakeoverBlocked): self.fence.call(lambda: self.fail('write'))

    def test_preflight_write_denied_while_vr_owns_robot(self):
        gate = TakeoverGate(); gate.observe(1)
        checked = CheckedFence(self.fence, gate)
        with self.assertRaises(TakeoverBlocked): checked.call(lambda: self.fail('write'))

if __name__=='__main__': unittest.main()
