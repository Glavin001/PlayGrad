"""Seeded ridge terrain and discrete controls for the default platform game."""

import math
from . import rect, Stream


def integer(x):
    return math.floor(x + 0.5)


def height(y):
    return integer(max(280, min(520, y)))


ROUTES = [
    (438, "terrace gap hill fork gap ridge"),
    (370, "gap fork valley terrace gap fork"),
    (410, "terrace stones hill fork stones"),
    (465, "hill gap terrace fork valley gap"),
]


def route(seed, perturbed):
    offset = 1 + ((seed >> 7) % 3) if perturbed else 0
    scales = [.86, .92, 1.08, 1.14] if perturbed else [.96, 1., 1.04]
    return [(seed+offset) % 4, scales[(seed >> 13) % len(scales)]]


def setup(s, rng):
    index, scale = s.get("route", (0, 1.))
    base, motifs = ROUTES[index]
    entity = rng
    if "layout_rng" in s:
        rng = Stream(s["layout_rng"])
    def rand(a, b):
        return a + int(rng.random() * (b - a))

    x = 0
    platforms, gaps, spikes, coins = [], [], [], []

    def terrain(w, y, scaled=True):
        nonlocal x
        if scaled:
            w = integer(w*scale)
        top = height(y)
        platforms.append(rect("platform", x, top, w, 760 - top, solid=True))
        x += w

    def gap(stone=False):
        nonlocal x
        last = platforms[-1]
        last["edge"] = True
        w = rand(56, 77) if stone else rand(62, 87)
        y = height(last["y"] + [-32, 0, 0, 32][rand(0, 4)])
        top = min(y, last["y"])
        gaps.append(rect("gap", x, top, w, 760 - top, cleared=False))
        x += w
        terrain(rand(180, 221) if stone else rand(230, 296), y)

    start = height(base + rand(-24, 25))
    terrain(rand(240, 301), start)
    preferred = set()
    for motif in motifs.split():
        origin = platforms[-1]["y"]
        if motif == "terrace":
            rise = rand(42, 67)
            terrain(rand(140, 176), origin - rise)
            terrain(rand(190, 256), origin - rise - rand(28, 43))
            terrain(rand(170, 226), origin - rand(8, 25))
        elif motif == "gap":
            gap()
        elif motif == "stones":
            gap(True)
            gap(True)
        elif motif in ("hill", "valley"):
            hill = motif == "hill"
            peak = height(origin - rand(88, 121) if hill else origin + rand(104,145))
            end = height(origin + rand(-16, 17))
            for i in range(1, 4):
                terrain(rand(90, 121), origin + (peak - origin) * i / 3)
            terrain(rand(140, 181) if hill else rand(145, 186), peak)
            for i in range(1, 4):
                terrain(rand(90, 121), peak + (end - peak) * i / 3)
        elif motif == "fork":
            count, stride = rand(3, 6), rand(125, 146)*scale
            lower = height(origin + rand(72, 105))
            upper = height(height(origin - rand(44, 69)) + rand(-10, 11))
            ledges = []
            u = x + 24
            for i in range(count):
                w = max(90, integer(stride - rand(24, 35)))
                ledges.append(rect("platform", u, upper, w, 18, solid=False))
                if i < count - 1:
                    u += w + (rand(68, 105) if i % 2 else rand(12, 19))
                    if i % 2:
                        upper = height(upper - rand(10, 23))
            preferred.add(len(platforms))
            terrain(u + w + 36 - x, lower, scaled=False)
            platforms.extend(ledges)
            terrain(rand(180, 226), lower)
        else:
            for rise in (35, 70, 102, 58, 24):
                top = origin - rise + rand(-7, 8)
                terrain(rand(130, 191), top)
    terrain(360, platforms[-1]["y"])
    if "layout_rng" in s:
        s["layout_rng"] = rng.state
        rng = entity

    order = rng.shuffle(range(len(platforms) - 1))
    for i in sorted(order, key=lambda i: i not in preferred):
        b = platforms[i]
        if not i or b["width"] < 170 or b.get("edge") or not b["solid"]:
            continue
        w = rand(30, 39)
        lo, hi = b["x"] + 105, b["x"] + b["width"] - w - 20
        if hi > lo:
            b["spike"] = rand(lo, hi + 1)
            spikes.append(rect("spike", b["spike"], b["y"] - 18, w, 18, cleared=False))
            if len(spikes) == 6 + integer(.75 * (s.get("difficulty", 1)-1)):
                break
    for i, b in enumerate(platforms):
        if b["solid"] and b["width"] >= 100:
            offset = 24 if "spike" in b else min(42, 0.28 * b["width"])
            b["checkpoint"] = integer(b["x"] + offset) if i else 52
    for i in [0] + [j for j in rng.shuffle(range(len(platforms))) if j]:
        b = platforms[i]
        lo = b["x"] + 30 if i else 120
        hi = min(b["x"] + b["width"] - 30, b.get("spike", math.inf) - 24)
        if b["width"] >= 72 and hi > lo:
            coins.append(
                rect(
                    "coin",
                    integer(lo + (hi - lo) * rng.random()),
                    b["y"] - 17,
                    20,
                    20,
                    r=10,
                    collected=False,
                )
            )
            if len(coins) == 18:
                break
    coins.sort(key=lambda item: item["x"])
    flag = rect("flag", x - rand(52, 75), platforms[-1]["y"] - 70, 22, 70)
    s.update(
        entities=platforms + gaps + spikes + coins + [flag],
        world_width=x,
        checkpoint=[52, start - 17],
        player=rect("player", 52, start - 17, 26, 34, vx=0.0, vy=0.0, on_ground=True),
        recovery=0.0,
        level=s.get("level", -1) + 1,
        respawns=s.get("respawns", 0),
    )


def advance(s, rng, dx, dy, keys, action, ticks=12):
    jump = bool(keys & {"w", "arrowup", "space", " "})
    queue = jump
    boost = 2 if keys & {"shift", "shiftleft", "shiftright"} else 1
    boost *= s.get("control_response", {}).get("move_scale", 1)
    for _ in range(ticks):
        p = s["player"]
        s["ticks"] += 1
        if s["recovery"] > 0:
            s["recovery"] = max(0, s["recovery"] - 1 / 60)
            continue
        vx, vy = p["vx"], p["vy"]
        vx += 13 * dx * boost
        if not keys & {"arrowleft", "arrowright", "a", "d"}:
            vx *= 0.86
        vx = max(-180 * boost, min(180 * boost, vx))
        if queue and p["on_ground"]:
            vy = -500 * s.get("control_response", {}).get("jump_scale", 1)
            p["on_ground"] = False
        queue = False
        if jump and vy < 0:
            vy -= 70 / 60
        vy += 980 / 60
        old, y = p["x"], p["y"]
        x = max(13, min(s["world_width"] - 13, old + vx / 60))
        platforms = [b for b in s["entities"] if b["type"] == "platform"]
        for b in platforms:
            l, r = b["x"], b["x"] + b["width"]
            crossing = (vx > 0 and old + 13 <= l + 1 and x + 13 > l) or (
                vx < 0 and old - 13 >= r - 1 and x - 13 < r
            )
            if b["solid"] and crossing and y - 17 < 760 and y + 17 > b["y"] + 3:
                if p["on_ground"] and y + 17 - b["y"] <= 12:
                    y = b["y"] - 17
                else:
                    x, vx = (l - 13 if vx > 0 else r + 13), 0
                break
        prior = y
        y += vy / 60
        landing = min(
            (
                b
                for b in platforms
                if vy >= 0
                and x + 11 > b["x"]
                and x - 11 < b["x"] + b["width"]
                and prior + 13 <= b["y"] <= y + 17
            ),
            key=lambda b: b["y"],
            default=None,
        )
        if landing:
            y, vy = landing["y"] - 17, 0
            point = landing.get("checkpoint", 0)
            if s["checkpoint"][0] < point <= x + 13:
                s["checkpoint"] = [point, y]
        p.update(x=x, y=y, vx=vx, vy=vy, on_ground=bool(landing))
        hit = False
        for e in s["entities"]:
            if e["type"] == "coin" and not e["collected"] and abs(x - e["x"]) < 23 and abs(y - e["y"]) < 27:
                e["collected"] = True
                s["score"] += 1
            if (
                e["type"] == "spike"
                and e["x"] - 13 < x < e["x"] + e["width"] + 13
                and e["y"] - 17 < y < e["y"] + 35
            ):
                hit = True
        if hit or y > 720:
            p.update(x=s["checkpoint"][0], y=s["checkpoint"][1], vx=0, vy=0, on_ground=True)
            s["recovery"] = 0.2
            s["respawns"] += 1
            continue
        for e in s["entities"]:
            if (
                (e["type"] == "spike" or e["type"] == "gap" and landing)
                and not e["cleared"]
                and x - 13 >= e["x"] + e["width"]
            ):
                e["cleared"] = True
                s["score"] += 1
        if x >= s["entities"][-1]["x"]:
            s["score"] += 1
            setup(s, rng)
