"""Country road driving. Default river-bends layout, generated in absolute coordinates."""

import itertools
import math
from functools import lru_cache
from math import atan2, cos, dist, floor, pi, sin

from .core import nearest, recovery

DEFAULT = (43, 26, 1.35, 4.0)
LANE = 1.15 - 0.34 * 0.65


def point(road, i):
    phase, amplitude = road[:2]
    width, depth, waves = road[2:] or DEFAULT[:3]
    right = width - 1.35
    x = 1.2 if i < 0 else 4 + i * ((right - 4) / 9)
    return x, depth / 2 + amplitude * sin(
        (x - 1.2) / (right - 1.2) * pi * 2 * waves + phase
    )


def checkpoint(road, i):
    x, y = point(road, i)
    a, b = point(road, i - 1), point(road, i + 1)
    theta = atan2(b[1] - a[1], b[0] - a[0])
    u, v = -1.33 * sin(theta), 1.33 * cos(theta)
    return [[x + u, y + v], [x - u, y - v]]


@lru_cache(maxsize=512)
def segment(road, i):
    controls = [point(road, k) for k in range(i - 1, i + 3)]

    def spline(a, b, c, d, t):
        # Keep browser arithmetic order. A one-ulp difference on a fence
        # can change whether the next coasting tick damps tangent speed.
        return 0.5 * (
            2 * b
            + (c - a) * t
            + (2 * a - 5 * b + 4 * c - d) * t * t
            + (-a + 3 * b - 3 * c + d) * t * t * t
        )

    rows = [
        tuple(spline(*coords, j / 9) for coords in zip(*controls)) for j in range(9)
    ]
    return [*rows, controls[2]]


def road_window(road, x):
    width = road[2] if len(road) > 2 else DEFAULT[0]
    i = floor((x - 4) / ((width - 1.35 - 4) / 9))
    start = max(-1, i - 2)
    return [
        p
        for k in range(start, max(start + 1, i + 3))
        for p in segment(tuple(road), k)[:-1]
    ]


def reset(s, r):
    phase = r.uniform(-0.65, 0.65)
    amplitude = (
        s.get("shape", DEFAULT)[3]
        * r.uniform(0.86, 1.12)
        * (-1 if r.random() < 0.5 else 1)
    )
    road = [phase, amplitude, *s.get("shape", [])[:3]]
    x, y = point(road, -1)
    ax, ay = point(road, 0)
    angle = atan2(ay - y, ax - x)
    u = recovery(s["seed"])
    offset = u.normal(0.15)
    x, y = x - sin(angle) * offset, y + cos(angle) * offset
    s.update(
        x=x,
        y=y,
        vx=0.0,
        vy=0.0,
        angle=angle + u.normal(pi / 9),
        road=road,
        collisions=0,
        checkpoint=checkpoint(road, 0),
        cooldown=0.0,
        offroad=False,
        distance=0.0,
    )


def drive_delta(
    vx,
    vy,
    angle,
    steer,
    throttle,
    brake,
    xp=math,
    difficulty=1,
    drive_scale=1,
    turn_scale=1,
):
    """Smooth acceleration and steering kernel, also usable with jax.numpy."""
    maximum, arctan2 = (max, math.atan2) if xp is math else (xp.maximum, xp.arctan2)
    speed_limit = (4.45 + 0.18 * difficulty) * drive_scale
    acceleration = (4.7 + difficulty * 0.14) * 1.5 * drive_scale
    dt = 1 / 60
    speed = math.sqrt(vx * vx + vy * vy) if xp is math else xp.hypot(vx, vy)
    angle = angle + steer * (2.9 * turn_scale * dt) * (0.45 + speed / speed_limit)
    if xp is math:
        angle = math.remainder(angle, math.tau)
    else:
        angle = arctan2(xp.sin(angle), xp.cos(angle))
    friction = 0.987 - difficulty * 0.004
    vx = (
        (vx + xp.cos(angle) * throttle * acceleration * dt)
        * (1.0 - 0.16 * brake)
        * friction
    )
    vy = (
        (vy + xp.sin(angle) * throttle * acceleration * dt)
        * (1.0 - 0.16 * brake)
        * friction
    )
    speed = math.sqrt(vx * vx + vy * vy) if xp is math else xp.hypot(vx, vy)
    scale = speed_limit / maximum(speed_limit, speed)
    return vx * scale, vy * scale, angle


def advance(s, c, ticks, r):
    for _ in range(ticks):
        old = s["x"], s["y"]
        vx, vy, angle = drive_delta(
            s["vx"],
            s["vy"],
            s["angle"],
            c.horizontal,
            "w" in c.keys,
            "s" in c.keys,
            difficulty=s.get("difficulty", 1),
            **s.get("control_response", {}),
        )
        pos = old[0] + vx * (1 / 60), old[1] + vy * (1 / 60)
        samples = road_window(s["road"], old[0])
        projection = min(
            (nearest(pos, a, b) for a, b in itertools.pairwise(samples)),
            key=lambda p: dist(p, pos),
        )
        dx, dy = pos[0] - projection[0], pos[1] - projection[1]
        distance = math.sqrt(dx * dx + dy * dy)
        s["cooldown"] = max(0, s["cooldown"] - 1000 / 60)
        if distance > LANE:
            nx, ny = (
                (pos[0] - projection[0]) / distance,
                (pos[1] - projection[1]) / distance,
            )
            pos = projection[0] + nx * LANE, projection[1] + ny * LANE
            outward = max(0, vx * nx + vy * ny)
            vx, vy = (vx - outward * nx) * 0.55, (vy - outward * ny) * 0.55
            if not s["offroad"] and not s["cooldown"]:
                s["collisions"] += 1
                s["cooldown"] = 300.0
        s.update(
            x=pos[0],
            y=pos[1],
            vx=vx,
            vy=vy,
            angle=angle,
            offroad=distance > LANE,
            distance=s["distance"] + dist(old, pos),
        )
        a, b = s["checkpoint"]
        # Motion per tick is less than one car radius, so a swept crossing
        # always includes an endpoint within that radius of the other segment.
        if (
            min(
                dist(p, nearest(p, u, v))
                for p, u, v in [(pos, a, b), (old, a, b), (a, old, pos), (b, old, pos)]
            )
            <= 0.34 + 1e-9
        ):
            s["score"] += 1
            s["checkpoint"] = checkpoint(s["road"], s["score"])
