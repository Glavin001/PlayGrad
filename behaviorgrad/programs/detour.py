"""Lead a path of three points past a rock. The conditions say what a right path is. They do not say which side to take, or where to turn."""
import behaviorgrad as bg


def apart(a, b, rock):
    """From the rock to the nearest point between a and b"""
    ax, ay, bx, by = a[0], a[1], b[0] - a[0], b[1] - a[1]
    t = bg.max(0, bg.min(1, ((rock[0] - ax) * bx + (rock[1] - ay) * by) / (bx * bx + by * by + 1e-6)))
    return bg.sqrt((ax + t * bx - rock[0]) ** 2 + (ay + t * by - rock[1]) ** 2 + 1e-9)


@bg.check
def detour(rock: bg.Many(bg.Real(-.4, .4), 2), size: bg.Real(.2, .5), *, path: bg.Many(bg.Real(-1, 1), 6)):
    points = [(-1, 0), path[0:2], path[2:4], path[4:6], (1, 0)]
    parts = list(zip(points, points[1:]))
    for a, b in parts:
        bg.need(apart(a, b, rock) >= size, "the path touches the rock")
    bg.need(sum(bg.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + 1e-9) for a, b in parts) <= 2.6, "the path is too long")


def above(rock, size):
    """The author's way: straight up, across, and down again."""
    top = rock[1] + size + .1
    return [-.5, top, 0, top, .5, top]


def below(rock, size): return [v if i % 2 == 0 else -v for i, v in enumerate(above([rock[0], -rock[1]], size))]
