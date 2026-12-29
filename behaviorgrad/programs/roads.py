"""Shortest ways. `trip`: from S to T over two places. `shortest`: over seven places and all 21 roads between them. A student sees the roads and has to say how long the way is.
`ways(10)` is the same program with ten places."""
import behaviorgrad as bg

km = bg.Real(1, 9, "km")


@bg.rule
def trip(SA: km, SB: km, AB: km, AT: km, BT: km):
    B = bg.min(SB, SA + AB)
    bg.step(B=B)
    return bg.min(SA + AT, B + BT)


def ways(places):
    """Places 0, 1, 2 ... lie one after the other. A road that skips places is a little shorter than the roads in between."""
    roads = [(i, j) for i in range(places) for j in range(i + 1, places)]

    @bg.rule
    def shortest(slow: bg.Many(bg.Real(1, 5, "min per km"), over=roads)):
        first = bg.table()
        first[0] = 0
        for j in range(1, places):
            first[j] = bg.min({i: first[i] + slow[i, j] * (j - i) ** .8 for i in range(j)})
        return first[places - 1]
    return shortest


PLACES = 7
shortest = ways(PLACES)
