"""Write an algorithm. A move adds one step: compare two places and swap them if they are in the wrong order.
The goal states only what makes the result right: every input ends up sorted. How is up to the student.
The author knows one method, bubble sort. It is not the shortest."""
import behaviorgrad as bg


def sorting(places):
    """Steps that put every row of noughts and ones in order put every row of anything in order, so those are the only inputs to look at."""
    inputs = range(2 ** places)
    pairs = {f"{i + 1}-{j + 1}": (i, j) for i in range(places) for j in range(i + 1, places)}
    def swapped(p, i, j): return p ^ (1 << i) ^ (1 << j)
    def wrong(p, i, j): return p >> i & 1 and not p >> j & 1  # a one stands before a nought
    unsorted = [p for p in inputs if any(wrong(p, i, i + 1) for i in range(places - 1))]

    class Sort(bg.Game):
        there = bg.Many(bg.Flag(), len(inputs), start=[True] * len(inputs))  # which rows can still turn up at this point
        limit = places * places

        @bg.action
        def compare(s, places: bg.Choice(*pairs)):
            pair = pairs[places]
            s.there = [0 if wrong(p, *pair) else bg.max(s.there[p], s.there[swapped(p, *pair)]) if wrong(swapped(p, *pair), *pair) else s.there[p] for p in inputs]

        def goal(s): return sum(s.there[p] for p in unsorted) <= 0

        def coach(s):
            """Bubble sort: swap the first neighbours that can still be in the wrong order."""
            for i in range(places - 1):
                if any(s.there[p] and wrong(p, i, i + 1) for p in inputs): return "compare", dict(places=f"{i + 1}-{i + 2}")
    return Sort


Sort4, Sort5, Sort6 = sorting(4), sorting(5), sorting(6)
