"""Collect two parts, join them, deliver the result. A bolt can get lost on the way, and then the task goes back a stage."""
import behaviorgrad as bg

PLACES = "bench", "store", "gate"


class Yard(bg.Game):
    place = bg.Choice(*PLACES)
    board = bolt = frame = bg.Flag()

    @bg.action
    def go(s, to: bg.Choice(*PLACES)):
        bg.need(s.place != to)
        s.place = to
        if s.bolt and bg.chance(.1): s.bolt = False
    @bg.action
    def take(s, part: bg.Choice("board", "bolt")): bg.need(s.place == "store"); setattr(s, part, True)
    @bg.action
    def join(s): bg.need(s.place == "bench" and s.board and s.bolt); s.board = s.bolt = False; s.frame = True


class Deliver(bg.Machine):
    game = Yard

    def collect(s):
        if s.board and s.bolt: return "join"

    def join(s):
        if s.frame: return "bring"
        if not (s.board and s.bolt): return "collect"

    def bring(s):
        if s.place == "gate": return bg.WIN
