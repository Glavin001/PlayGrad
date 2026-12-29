"""A machine has one of four faults. Two tests can be made, each takes one move and rules out half of the faults. The student sees what the tests said, but never the fault.

One wrong part and the job is lost. So both tests have to come first. A player that knows the fault never needs a test.
"""
import behaviorgrad as bg


class Repair(bg.Game):
    fault = bg.Count(0, 3, start=(0, 3))
    power = bg.Flag()    # tested whether the fault is in the power half, 2 or 3
    noise = bg.Flag()    # tested whether the fault is an odd one, 1 or 3
    done = bg.Count(0, 2)

    @bg.action
    def test_power(s): bg.need(not s.power); s.power = True

    @bg.action
    def test_noise(s): bg.need(not s.noise); s.noise = True

    @bg.action
    def replace(s, part: bg.Count(0, 3)):
        s.done = bg.where(part == s.fault, 1, 2)

    def see(s): return s.power * (2 * (s.fault // 2) - 1), s.noise * (2 * (s.fault % 2) - 1)
    def goal(s): return s.done == 1
    def lost(s): return s.done == 2
