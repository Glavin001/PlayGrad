"""Levels whose player falls whatever it does: can it touch anything that is not deadly before it lands on the deadly floor?

python -m reference.heavy_levels   (reads the shipped JSON only, so gravity is 9.81 and not the authors')
The player is one body, and its thrusters point through its center, so it does not turn before a contact. Each thruster gives an
acceleration between 0 and its maximum, along x or y. After t seconds the center is therefore inside a rectangle that grows with t^2.
"""
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parents[1] / "upstream/Kinetix/kinetix/levels"
LEVELS = "l/h8_maze_2", "l/h11_obstacle_avoidance", "l/h12_platformer_1", "l/h13_platformer_2", "l/h16_thruster_goal"


def box(b, circle):
    """half width, half height"""
    if circle:
        return b["radius"], b["radius"]
    v = np.array([[*x.values()] for x in b["vertices"].values()][:b["n_vertices"]])
    return tuple(np.abs(v).max(0))


def analyze(name):
    d = json.loads((ROOT / f"{name}.json").read_text())
    s, p = d["env_state"], d["env_params"]
    shapes = [(b, k == "circle") for k in ("polygon", "circle") for b in s[k] if b["active"]]
    (me, round_), = [x for x in shapes if x[0]["inverse_mass"] > 0]
    g, a = abs(s["gravity"]["1"]), np.zeros(2)
    lo, hi = np.zeros(2), np.zeros(2)
    for t in s["thruster"]:
        if t["active"]:
            r, (x, y) = t["rotation"], t["relative_position"].values()
            assert abs(x * math.sin(r) - y * math.cos(r)) < 1e-3
            a = t["power"] * p["base_thruster_power"] * me["inverse_mass"] * np.array([math.cos(r), math.sin(r)])
            lo, hi = lo + np.minimum(a, 0), hi + np.maximum(a, 0)
    w, h = box(me, round_)
    x0, y0 = me["position"].values()
    floor = .4
    end = math.sqrt(2 * (y0 - h - floor) / (g - hi[1]))
    touch = {}
    for b, c in shapes:
        if b is me or b["role"] == 3:
            continue
        if b["n_vertices"] == 4 and not c and max(box(b, c)) > 2:  # walls and ceiling
            left, right, top = 0., 5., 5.
            reach = min(x0 + lo[0] * end**2 / 2 - w - left, right - (x0 + hi[0] * end**2 / 2 + w), top - y0 - h)
        else:
            bw, bh = box(b, c)
            x, y = b["position"].values()
            t = np.linspace(0, end, 4001)[1:]**2 / 2
            dx = np.maximum(np.maximum(x - bw - (x0 + hi[0] * t + w), x0 + lo[0] * t - w - x - bw), 0)
            dy = np.maximum(np.maximum(y - bh - (y0 + (hi[1] - g) * t + h), y0 - g * t - h - y - bh), 0)
            reach = np.hypot(dx, dy).min()
        key = {0: "solid", 2: "goal"}[b["role"]]
        touch[key] = min(touch.get(key, 9.), float(reach))
    return dict(level=name, density=me["density"], best_lift=float(hi[1]), gravity=g, seconds_until_floor=end, closest_gap=touch)


if __name__ == "__main__":
    for n in LEVELS:
        print(json.dumps(analyze(n)))
