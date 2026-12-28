"""Rover arena. Coordinates and rates follow Player-1's default twin hangars."""

import math
from copy import deepcopy
from . import LAYOUTS, rect, Stream

LAYOUT = LAYOUTS[1]


def clamp(x, l, h):
    return max(l, min(h, x))


def distance(x, y, obj):
    return math.hypot(obj["x"] - x, obj["y"] - y)


def hits(x, y, r, obstacle):
    l, t, right, bottom = obstacle
    return math.hypot(x - clamp(x, l, right), y - clamp(y, t, bottom)) <= r


def blocked(x, y, r, obstacles, regions):
    return not any(l <= x <= right and t <= y <= b for l, t, right, b in regions) or any(
        hits(x, y, r, ob) for ob in obstacles
    )


def bounds(regions):
    xs, ys, us, vs = zip(*regions)
    return min(xs), min(ys), max(us), max(vs)


def setup(s, rng, floor=LAYOUT, entities=None):
    walls = deepcopy(floor["walls"])
    regions = floor["regions"]
    left, top, right, bottom = bounds(regions)
    for _ in range(4 + int(4 * rng.random())):
        for _ in range(120):
            w, h = 50 + 56 * rng.random(), 42 + 40 * rng.random()
            x = left + w + (right-left - 2 * w) * rng.random()
            y = top + h + (bottom-top - 2 * h) * rng.random()
            if blocked(x, y, math.hypot(w, h) / 2 + 24, floor["walls"], regions):
                continue
            box = [x - w / 2, y - h / 2, x + w / 2, y + h / 2]
            if hits(569, 320, 105, box):
                continue
            if any(
                box[0] - 35 < r and box[2] + 35 > l and box[1] - 35 < b and box[3] + 35 > t
                for l, t, r, b in walls
            ):
                continue
            walls.append(box)
            break
    if entities:
        s["isolated"] = True
        rng = entities
    zones = []
    for _ in range(3):
        for _ in range(80):
            x, y = left + 48 + (right-left-96)*rng.random(), top + 48 + (bottom-top-96)*rng.random()
            if (
                math.hypot(x - 569, y - 320) >= 145
                and not blocked(x, y, 42, walls, regions)
                and all(distance(x, y, zone) >= 115 for zone in zones)
            ):
                break
        zones.append(
            dict(
                x=x,
                y=y,
                rx=68 + 54 * rng.random(),
                ry=56 + 52 * rng.random(),
                weight=0.65 + 0.9 * rng.random(),
            )
        )
    s.update(
        player=rect("player", 569, 320, 30, 30, r=15),
        cursor=[669, 320],
        serial=0,
        next_fire=0,
        zones=zones,
        walls=walls,
        enemies=[],
        damage=0,
        shots=0,
        regions=deepcopy(regions),
    )
    for _ in range(5):
        spawn(s, rng)
    publish(s)


def publish(s):
    s["entities"] = [rect("obstacle", l, t, r - l, b - t) for l, t, r, b in s["walls"]] + s["enemies"]


def spawn(s, rng):
    left, top, right, bottom = bounds(s["regions"])
    speed = (10 + s.get("difficulty", 1) * 2) * 3
    def available(x, y):
        return (
            distance(x, y, s["player"]) >= 125
            and not blocked(x, y, 25, s["walls"], s["regions"])
            and all(distance(x, y, e) >= 56 for e in s["enemies"])
        )

    for _ in range(120):
        roll = rng.random() * sum(z["weight"] for z in s["zones"])
        for zone in s["zones"]:
            roll -= zone["weight"]
            if roll <= 0:
                break
        x = clamp(zone["x"] + zone["rx"] * (rng.random() + rng.random() - 1), left+32, right-32)
        y = clamp(zone["y"] + zone["ry"] * (rng.random() + rng.random() - 1), top+32, bottom-32)
        if available(x, y):
            break
    else:
        x, y = next((left+i, top+j) for j in range(45, int(bottom-top-45)+1, 50)
                    for i in range(45, int(right-left-45)+1, 50) if available(left+i, top+j))
    if s.get("isolated"):
        rng = Stream(int(rng.random()*2**32))
    a = (2 * rng.random() - 1) * math.pi
    s["enemies"].append(
        rect(
            "enemy",
            x,
            y,
            34,
            34,
            r=17,
            id=f"enemy_{s['serial']}",
            angle=a,
            heading=(2 * rng.random() - 1) * math.pi,
            rate=0.8 + 0.75 * rng.random(),
            timer=0.55 + 1.2 * rng.random(),
            touching=False,
            vx=speed * math.cos(a),
            vy=speed * math.sin(a),
        )
    )
    if s.get("isolated"):
        s["enemies"][-1]["behavior_rng"] = rng.state
    s["serial"] += 1


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def enemy_tick(e, s, rng):
    e["timer"] -= 1 / 60
    if e["timer"] <= 0:
        e["heading"] = (2 * rng.random() - 1) * math.pi
        e["rate"] = 0.8 + 0.75 * rng.random()
        e["timer"] += 0.55 + 1.2 * rng.random()
    a = wrap(e["angle"] + clamp(wrap(e["heading"] - e["angle"]), -e["rate"] / 60, e["rate"] / 60))
    speed = (10 + s.get("difficulty", 1) * 2) * 3
    x, y = e["x"] + speed / 60 * math.cos(a), e["y"] + speed / 60 * math.sin(a)
    if blocked(x, e["y"], 17, s["walls"], s["regions"]):
        e["heading"] = a = wrap(math.pi - a)
    else:
        e["x"] = x
    if blocked(e["x"], y, 17, s["walls"], s["regions"]):
        e["heading"] = a = wrap(-a)
    else:
        e["y"] = y
    p = s["player"]
    touch = distance(e["x"], e["y"], p) <= 32
    if touch and not e["touching"]:
        e["heading"] = a = math.atan2(e["y"] - p["y"], e["x"] - p["x"])
        s["damage"] += 1
    e.update(angle=a, touching=touch, vx=speed * math.cos(a), vy=speed * math.sin(a))


def shoot(s, rng):
    s["next_fire"] = s["ticks"] + 6
    s["shots"] += 1
    p = s["player"]
    x, y = p["x"], p["y"]
    dx, dy = s["cursor"][0] - x, s["cursor"][1] - y
    norm = math.hypot(dx, dy)
    dx, dy = dx / (norm or 1), dy / (norm or 1)
    # Intersect a ray with cover slabs, then with each rover's circle.
    nearest, victim = math.inf, None
    for l, t, r, b in s["walls"]:
        near, far = 0.0, math.inf
        for origin, direction, low, high in ((x, dx, l - 2, r + 2), (y, dy, t - 2, b + 2)):
            if not direction:
                if not low <= origin <= high:
                    far = -1.0
                continue
            v, w = (low - origin) / direction, (high - origin) / direction
            near, far = max(near, min(v, w)), min(far, max(v, w))
        if near <= far:
            nearest = min(nearest, near)
    for e in s["enemies"]:
        u, v = e["x"] - x, e["y"] - y
        # The native segment-circle test returns t=0 for an origin inside
        # the circle. Preserve entity order when multiple targets overlap.
        if u*u + v*v <= 17**2:
            if nearest > 0:
                nearest, victim = 0., e
            continue
        if norm <= 1e-6:
            continue
        disc = 17**2 - (u * dy - v * dx) ** 2
        if disc >= 0:
            a = u * dx + v * dy
            entry = a - math.sqrt(disc)
            if 0 <= entry < nearest:
                nearest, victim = entry, e
    if victim:
        s["enemies"].remove(victim)
        s["score"] += 1
        spawn(s, rng)


def advance(s, rng, dx, dy, keys, action, ticks=12):
    m = action.get("mouse", {})
    if m.get("mode", "relative") != "relative":
        raise ValueError("relative mouse only")
    for i, (name, size) in enumerate((("dx", 1138), ("dy", 640))):
        s["cursor"][i] = clamp(s["cursor"][i] + size * m.get(name, 0) / 1000 / s.get("zoom", 1), 0, size)
    held = action.get("mouse_hold", {}).get("button") == "left"
    if action.get("mouse_click", {}).get("button") == "left" or held and s["ticks"] >= s["next_fire"]:
        shoot(s, rng)
    p = s["player"]
    scale = 5 * s.get("control_response", {}).get("move_scale", 1) / max(1, math.hypot(dx, dy))
    for _ in range(ticks):
        s["ticks"] += 1
        if not blocked(p["x"] + scale * dx, p["y"], 15, s["walls"], s["regions"]):
            p["x"] += scale * dx
        if not blocked(p["x"], p["y"] + scale * dy, 15, s["walls"], s["regions"]):
            p["y"] += scale * dy
        if held and s["ticks"] >= s["next_fire"]:
            shoot(s, rng)
        for e in s["enemies"]:
            behavior = Stream(e["behavior_rng"]) if s.get("isolated") else rng
            enemy_tick(e, s, behavior)
            if s.get("isolated"):
                e["behavior_rng"] = behavior.state
    publish(s)
