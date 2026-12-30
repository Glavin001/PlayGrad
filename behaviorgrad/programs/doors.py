"""A prize is behind one of two doors. Reading the note takes three moves and tells which one. The student sees the note, but never the prize.

A player that knows the whole state goes straight to the right door, so its best moves never say that reading is worth it.
"""
import behaviorgrad as bg


class Doors(bg.Game):
    side = bg.Count(0, 1, start=(0, 1))
    read = bg.Count(0, 3)
    done = bg.Count(0, 2)

    @bg.action
    def look(s): bg.need(s.read < 3); s.read += 1

    @bg.action
    def go(s, way: bg.Count(0, 1)):
        if way == s.side: s.done = 1
        else: s.done = 2

    def see(s):
        if s.read >= 3: return s.read, 2 * s.side - 1
        return s.read, 0

    def goal(s): return s.done == 1
    def lost(s): return s.done == 2
