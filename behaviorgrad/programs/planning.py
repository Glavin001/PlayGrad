"""Two small planning rules. `reserve`: how much stock must be there at the start so that it never runs out. `route`: the shortest of a few ways."""
import behaviorgrad as bg


@bg.rule
def reserve(change: bg.Many(bg.Count(-5, 5), 4)):
    stock = low = 0
    for c in change:
        stock = stock + c
        if stock < low: low = stock
        bg.step(stock=stock, low=low)
    return -low


@bg.rule
def route(delay: bg.Real(0, 5), closed: bg.Flag()):
    roads = [("S", "A", 2), ("S", "B", 3), ("B", "T", 4)] + ([] if closed else [("A", "T", 3 + delay)])
    far = {"S": 0}
    for _ in range(3):
        for a, b, time in roads:
            if a in far and (b not in far or far[a] + time < far[b]): far[b] = far[a] + time
    return far["T"]
