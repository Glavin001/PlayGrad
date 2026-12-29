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


class Clumsy(Through):
    """The same goal, and one way to reach it that always works and is far from the best."""
    def coach(s):
        """Creep far back, line up, stop, and only then charge."""
        aim = bg.max(-1, bg.min(1, -2 * s.y - 3 * s.up))
        charging = s.x < -.3 and s.right > .05
        if charging or s.x <= -1.3 and s.right > -.3 and abs(s.y) < .1 and abs(s.up) < .1: return 1., bg.max(-1, bg.min(1, -s.y - s.up))
        if s.x > -1.3: return -.5 if s.right > -.6 else 0., aim
        return bg.max(0, bg.min(1, -4 * s.right)), aim
