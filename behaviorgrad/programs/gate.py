"""The run-up in two dimensions: a fast sledge breaks through a gate in a wall, a slow one stops. Four quantities are too many for a grid.
The goal says nothing about backing away first, or about lining up with the gate."""
import behaviorgrad as bg


class Sledge(bg.Game):
    x = bg.Real(-2, .2, start=(-.4, -.2))
    y = bg.Real(-1, 1, start=(-.6, .6))
    right = bg.Real(-2, 2, start=0.)
    up = bg.Real(-2, 2, start=0.)
    limit = 50

    @bg.action
    def push(s, sideways: bg.Real(-1, 1), upwards: bg.Real(-1, 1)):
        s.right += .1 * sideways
        s.up += .1 * upwards
        s.x += .1 * s.right
        s.y += .1 * s.up
        if s.x >= 0 and (s.right < 1.2 or abs(s.y) > .2): s.x = s.right = 0.


class Through(bg.Machine):
    game = Sledge

    def go(s):
        if s.x >= 0 and s.right >= 1.2: return bg.WIN
