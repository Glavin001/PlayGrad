"""Shortest ways. `trip`: from S to T over two places. `shortest`: over seven places and all 21 roads between them. A student sees the roads and has to say how long the way is."""
import behaviorgrad as bg

km = bg.Real(1, 9, "km")


@bg.rule
def trip(SA: km, SB: km, AB: km, AT: km, BT: km):
    B = bg.min(SB, SA + AB)
    bg.step(B=B)
    return bg.min(SA + AT, B + BT)


PLACES = 7
ROADS = [(i, j) for i in range(PLACES) for j in range(i + 1, PLACES)]


@bg.rule
def shortest(slow: bg.Many(bg.Real(1, 5, "min per km"), len(ROADS))):
    """Places 0 to 6 lie one after the other. A road that skips places is a little shorter than the roads in between."""
    minutes = {road: s * (road[1] - road[0]) ** .8 for road, s in zip(ROADS, slow)}
    first = [0.]
    for j in range(1, PLACES):
        first.append(bg.min(*(first[i] + minutes[i, j] for i in range(j))))
        bg.step(first=first[j])
    return first[-1]
