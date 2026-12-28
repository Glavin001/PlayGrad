"""Highway steering with seeded, capacity-limited coin streams."""

from math import floor, tau

from .core import RNG, clip


def draw(s, r, spin=False):
    # Isolated scene draws advance the shared stream without using its value.
    if "legacy_rng" in s:
        master = RNG(s["legacy_rng"])
        value = master.random()
        s["legacy_rng"] = master.state
        if not spin:
            return r.random()
    else:
        value = r.random()
    if spin and "spin_rng" in s:
        palette = RNG(s["spin_rng"])
        value = palette.random()
        s["spin_rng"] = palette.state
    return value


CENTERS = [-3.6 + (i + 0.5) * 1.8 for i in range(4)]


def create(s, lane, ahead, r):
    s["serial"] += 1
    return {
        "id": f"coin_{s['serial']}",
        "lane": lane,
        "x": CENTERS[lane],
        "z": s["z"] + ahead,
        "spin": draw(s, r, True) * tau,
    }


def available(s):
    return [i for i in range(4) if sum(c["lane"] == i for c in s["coins"]) < 4]


def gap(s, r):
    scale = max(0.72, 1 - 0.08 * (s.get("difficulty", 1) - 1))
    return 200 * scale + (325 * scale - 200 * scale) * draw(s, r)


def reset(s, r):
    s.update(x=0.0, z=2.65, serial=0, coins=[], missed=0, distance=0, steer=0.0)
    ahead, lanes = 5.67, list(range(4))
    while len(s["coins"]) < 13 and ahead < 57.35:
        choices = lanes or available(s)
        lane = choices[int(draw(s, r) * len(choices))]
        if lanes:
            lanes.remove(lane)
        s["coins"].append(create(s, lane, ahead, r))
        ahead += gap(s, r) * 0.018
    s["next"] = gap(s, r)


def advance(s, c, ticks, r):
    scales = s.get("control_response", {})
    speed = floor(10 * (0.85 + s.get("difficulty", 1) * 0.15) + 0.5)
    speed *= scales.get("drive_scale", 1)
    steer = 0.15 * scales.get("move_scale", 1)
    for _ in range(ticks):
        s["steer"] += (c.horizontal - s["steer"]) * 0.22
        s["x"] = clip(s["x"] + steer * c.horizontal, -3.16, 3.16)
        if s["distance"] >= s["next"]:
            s["next"] = s["distance"] + gap(s, r)
            if len(s["coins"]) < 13:
                choices = available(s)
                lane = choices[int(draw(s, r) * len(choices))]
                coin = create(s, lane, 57.35, r)
                if not any(
                    a["lane"] == lane and abs(a["z"] - coin["z"]) <= 0.62 * 2.2
                    for a in s["coins"]
                ):
                    s["coins"].append(coin)
        s["z"] += speed * 0.018
        s["distance"] += speed
        kept = []
        for coin in s["coins"]:
            coin["spin"] += 0.14
            dx = max(0.0, abs(coin["x"] - s["x"]) - 0.44)
            dz = max(0.0, abs(coin["z"] - s["z"]) - 0.75)
            if coin["z"] < s["z"] - 5.45:
                s["missed"] += 1
            elif dx * dx + dz * dz <= 0.31**2:
                s["score"] += 1
            else:
                kept.append(coin)
        s["coins"] = kept
