"""A door that only opens for a fast cart. The cart has to back away first, which looks like the wrong direction."""
import behaviorgrad as bg


class Cart(bg.Game):
    x = bg.Real(-2, .2, start=-.3)
    v = bg.Real(-2, 2, start=0.)
    limit = 40

    @bg.action
    def push(s, force: bg.Real(-1, 1)):
        s.v += .1 * force
        s.x += .1 * s.v
        if s.x >= 0 and s.v < 1.2: s.x = s.v = 0.


class RunUp(bg.Machine):
    game = Cart

    def back_away(s):
        if s.x <= -.95: return "charge"

    def charge(s):
        if s.x >= 0 and s.v >= 1.2: return bg.WIN


class JustGo(bg.Machine):
    """The same goal without the first stage. The distance to it is honest and leads into the closed door."""
    game = Cart
    charge = RunUp.charge
