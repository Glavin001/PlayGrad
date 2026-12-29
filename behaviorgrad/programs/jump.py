"""Run and jump over a ditch. Too slow or too late and the runner falls in."""
import behaviorgrad as bg


class Ditch(bg.Game):
    x = bg.Real(0, 2.4, start=(0., .3))
    height = bg.Real(-.2, .6, start=0.)
    rise = bg.Real(-2.5, 2.5, start=0.)
    limit = 60

    @bg.action
    def move(s, run: bg.Real(0, 1), jump: bg.Flag()):
        ground = s.height <= 0 and (s.x < 1 or s.x > 1.5)
        if ground: s.rise = 2.4 if jump else 0.
        else: s.rise -= .5
        s.x += .1 * run
        s.height += .1 * s.rise
        if s.height < 0 and (s.x < 1 or s.x > 1.5): s.height = 0.


class Cross(bg.Machine):
    game = Ditch

    def cross(s):
        if s.height < 0: return bg.LOSE
        if s.x >= 2 and s.height <= 0: return bg.WIN
