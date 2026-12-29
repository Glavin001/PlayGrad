"""Make a tool from wood and ore. The amounts decide what can still be made, so some moves lose the game long before it shows."""
import behaviorgrad as bg


class Workshop(bg.Game):
    trees = bg.Count(start=2)
    log = plank = handle = ore = tool = bg.Count()

    @bg.action
    def chop(s): bg.need(s.trees >= 1); s.trees -= 1; s.log += 1
    @bg.action
    def cut(s): bg.need(s.log >= 1); s.log -= 1; s.plank += 3
    @bg.action
    def burn(s): bg.need(s.plank >= 1); s.plank -= 1
    @bg.action
    def carve(s): bg.need(s.plank >= 2); s.plank -= 2; s.handle += 1
    @bg.action
    def mine(s): bg.need(s.ore < 2); s.ore += 1
    @bg.action
    def build(s): bg.need(s.handle >= 1 and s.ore >= 2); s.handle -= 1; s.ore -= 2; s.tool += 1


class MakeTool(bg.Machine):
    game = Workshop

    def prepare(s):
        if s.handle >= 1 and s.ore >= 2: return "build"

    def build(s):
        if s.tool >= 1: return bg.WIN
        if s.handle < 1 or s.ore < 2: return "prepare"
