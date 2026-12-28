"""Player-1 continuous-navigation reset on the central-barriers layout."""

from math import atan2, cbrt, dist, pi

from .core import RNG, recovery, wrap
from .geometry import along, clear, inside, path

BARRIERS = [(0, -6.5, 3.4, 1.3), (-3.6, -9.0, 1.8, 1.4), (3.6, -9.0, 1.8, 1.4)]
ANCHORS = [(0, -8), (-5.8, -7), (5.8, -7), (0, -12)]
TARGETS = [
    (0, -3.4),
    (-4.7, -3.4),
    (4.7, -3.4),
    (-5.9, -6.5),
    (5.9, -6.5),
    (-5.9, -11.2),
    (5.9, -11.2),
    (0, -11.4),
]


def barriers(r):
    specs = r.choice(
        [
            [(-1.5, -6.3, 2.6, 1.3), (2.9, -8.3, 1.8, 1.6), (-2.7, -9.8, 1.8, 1.3)],
            [(-3.0, -6.6, 2.4, 1.3), (3.0, -6.6, 2.4, 1.3), (0.0, -9.0, 2.5, 1.3)],
        ]
    )
    offset = r.uniform(-0.35, 0.35)
    return [[x + offset, z, w, d] for x, z, w, d in specs]


def valid(p, radius, boxes=BARRIERS):
    return (
        abs(p[0]) <= 8 - radius
        and abs(p[1] + 8) <= 8 - radius
        and not any(inside(p, box, radius) for box in boxes)
    )


def spawn(p, rng, first, boxes=BARRIERS):
    candidates = [t for t in TARGETS if valid(t, 1.4, boxes) and dist(p, t) >= 4]
    if first:
        candidates = [
            t for t in candidates if abs(t[0] - p[0]) < 0.35 * (p[1] - t[1])
        ] or candidates
    return rng.choice(candidates)


def reset(s, r, player=None):
    boxes = s.get("barriers", BARRIERS)

    def fits(p, radius):
        return valid(p, radius, boxes)

    pose = player or r
    cam = RNG(s["seed"] or 0x6D2B79F5) if player else r
    start = pose.uniform(-0.35, 0.35), -1.2 + pose.uniform(-0.2, 0.2)
    yaw, pitch = cam.uniform(-0.11, 0.11), cam.uniform(-0.04, 0.04)
    goal = spawn(start, r, True, boxes)
    u = recovery(s["seed"])
    first = u.choice(range(3))
    for k in range(3):
        x, z, w, d = boxes[(first + k) % 3]
        lateral = u.uniform(-0.15, 0.15) * w
        a = (x + lateral, z + d / 2 + u.uniform(0.7, 1.0))
        b = (x - lateral, z - d / 2 - u.uniform(1.2, 1.5))
        if not fits(a, 0.34) or not fits(b, 1.1) or clear(a, b, boxes, 0.24):
            continue
        if len(path(a, b, boxes, 0.34, ANCHORS, fits)) < 3:
            continue
        player = path(start, a, boxes, 0.34, ANCHORS, fits)
        target = path(goal, b, boxes, 1.1, ANCHORS, fits)
        if not player or not target:
            continue
        for _ in range(32):
            t = 1 - cbrt(1 - u.random())
            p, g = along(player, t), along(target, t)
            if dist(p, g) < 2:
                continue
            theta = wrap(yaw + u.normal(pi / 6) + t * atan2(g[0] - p[0], p[1] - g[1]))
            s.update(
                x=p[0],
                z=p[1],
                yaw=theta,
                pitch=pitch,
                goal=g,
                collisions=0,
                blocked=False,
            )
            return
    raise ValueError("no valid navigation reset")


def advance(s, c, ticks, r):
    boxes = s.get("barriers", BARRIERS)
    c.look(s, 1.05)
    dx, dz = c.move(
        s["yaw"] - pi / 2, 6 * s.get("control_response", {}).get("move_scale", 1)
    )
    for _ in range(ticks):
        p = s["x"], s["z"]
        q = p[0] + dx, p[1] + dz
        blocked = not (valid(q, 0.24, boxes) and clear(p, q, boxes, 0.24))
        if blocked and not s["blocked"]:
            s["collisions"] += 1
        s["blocked"] = blocked
        if not blocked:
            s["x"], s["z"] = q
            if dist(q, s["goal"]) <= 0.95:
                s["score"] += 1
                s["goal"] = list(spawn(q, r, False, boxes))
