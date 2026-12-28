"""Seeded harmonic circuits, centripetal Catmull-Rom paths, and fence dynamics."""

import math
import numpy as np
from scipy.spatial import cKDTree

from . import rect

# Fourier coefficients in upstream profile order. See notices/Player-1.txt.
PROFILES = np.array(
    [
        [
            0.000367,
            0.161220,
            -0.306228,
            0.107462,
            0.103836,
            0.014037,
            -0.023046,
            0.160220,
            -0.011443,
            0.072846,
            -0.144094,
            0.112325,
            -0.052941,
            -0.013478,
            -0.057283,
            -0.069792,
        ],
        [
            -0.171534,
            0.066383,
            -0.028745,
            0.303892,
            0.031206,
            -0.016264,
            -0.061828,
            0.043643,
            0.004208,
            -0.018726,
            0.017531,
            -0.132326,
            0.013030,
            0.043540,
            -0.030138,
            0.058691,
        ],
        [
            0.135631,
            -0.107693,
            0.303983,
            -0.141448,
            -0.016348,
            -0.115708,
            0.198965,
            0.095789,
            -0.000469,
            -0.038791,
            -0.052853,
            0.060942,
            -0.017839,
            -0.030305,
            0.004591,
            0.075006,
        ],
        [
            0.099390,
            0.307691,
            -0.002155,
            0.098886,
            0.029946,
            -0.069751,
            0.024505,
            -0.061197,
            0.158471,
            0.069602,
            -0.013667,
            0.145692,
            0.051207,
            0.063141,
            -0.018490,
            -0.030336,
        ],
    ]
)


def norm(x):
    return np.linalg.norm(x, axis=-1)


def distances(path):
    return np.r_[0.0, np.cumsum(norm(np.diff(path, axis=0)))]


def sample(path, d, at):
    return np.stack([np.interp(at, d, v) for v in path.T], axis=-1)


def spline(controls):
    segments = []
    for i in range(48):
        p, q, r, t = controls[[(i + j) % 48 for j in (-1, 0, 1, 2)]]
        a, b, c = np.sqrt(norm(np.diff([p, q, r, t], axis=0)))
        n = max(12, math.ceil(b * b / 1.2))
        x = np.arange(n)[:, None] * b / n
        first = q + x * (q - p) / a
        mid = q + x * (r - q) / b
        last = r + (x - b) * (t - r) / c
        lo = first + (mid - first) * (x + a) / (a + b)
        hi = mid + (last - mid) * x / (b + c)
        segments.append(lo + (hi - lo) * x / b)
    dense = np.vstack([*segments, controls[0]])
    d = distances(dense)
    return sample(dense, d, np.linspace(0, d[-1], math.ceil(d[-1] / 4) + 1))


def valid(path):
    pts = path[:-1]
    a = np.roll(pts, 3, axis=0) - pts
    b = np.roll(pts, -3, axis=0) - pts
    twice_area = abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    if np.any(norm(a) * norm(b) * norm(a - b) < 2 * (50 - 1e-7) * twice_area):
        return False
    # Endpoints of every pair of non-neighboring sections must clear
    # the opposite segment. A crossing also fails this four-pixel mesh.
    n = len(pts)
    limit = math.ceil(150 * n / distances(path)[-1])
    i, j = cKDTree(pts).query_pairs(128, output_type="ndarray").T
    mask = np.minimum(j - i, n - j + i) > limit
    i, j = i[mask], j[mask]
    for left, right in ((i, j), (j, i)):
        p, q = path[left], path[left + 1]
        for r in (path[right], path[right + 1]):
            if np.any(norm(r - project(r, p, q)) < 120 - 1e-7):
                return False
    return True


def project(point, p, q):
    v = q - p
    f = np.sum((point - p) * v, axis=-1) / np.sum(v * v, axis=-1)
    return p + v * np.clip(f, 0, 1)[..., None]


def angle(v):
    return math.atan2(v[1], v[0])


def wrap(a):
    a = math.fmod(a, math.tau)
    if a > math.pi:
        a -= math.tau
    if a < -math.pi:
        a += math.tau
    return a


def circuit(rng, track_scale=(1., 1.)):
    def vary(a):
        return (2 * rng.random() - 1) * a

    center = np.array([800 + vary(3), 450 + vary(3)])
    profile = int(4 * rng.random())
    for attempt in range(28):
        if attempt < 24:
            fade = 1 - attempt / 23
            scale = np.array([1 + vary(0.035) * fade, 1 + vary(0.035) * fade])
            scale *= [1 if rng.random() >= 0.5 else -1 for _ in range(2)]
            rotation = math.pi * int(2 * rng.random()) + vary(0.025) * fade
            x, y = vary(0.045) * fade, vary(0.045) * fade
            coeff = PROFILES[profile].copy()
            if fade:
                for j in range(16):
                    coeff[j] += vary((0.012, 0.009, 0.006, 0.0035)[j // 4]) * fade
        else:
            coeff = PROFILES[(profile + attempt - 24) % 4]
            x = y = rotation = 0.0
            scale = np.ones(2)
        t = np.arange(48) * math.tau / 48
        coords = np.stack([np.cos(t), np.sin(t)], axis=1)
        for h, m in enumerate(coeff.reshape((4, 2, 2)), 2):
            coords += np.stack([np.cos(h * t), np.sin(h * t)], axis=1) @ m.T
        base = 2 * (coords - coords.min(axis=0)) / np.ptp(coords, axis=0) - 1
        vertices = (base @ [[1.0, y], [x, 1.0]]) * scale * [730 * track_scale[0] * 0.9, 375 * track_scale[1] * 0.94]
        c, s = math.cos(rotation), math.sin(rotation)
        path = spline(center + vertices @ [[c, s], [-s, c]])
        if valid(path):
            break
    else:
        raise ValueError("no valid circuit")
    if rng.random() < 0.5:
        path = path[::-1]
    d = distances(path)
    target = d[-1] * rng.random()

    def score(offset):
        a, b, c = sample(path, d, (target + offset + np.array([-18.0, 0.0, 18.0])) % d[-1])
        return abs(wrap(angle(c - b) - angle(b - a))) + 0.03 * abs(offset) / 32

    at = (target + min(range(-32, 33, 4), key=score)) % d[-1]
    u = np.searchsorted(d, at)
    start = sample(path, d, at)
    return np.vstack([start, path[u:-1], path[:u], start])


def setup(s, rng):
    path = circuit(rng, s.get("track_scale", (1., 1.)))
    d = distances(path)
    stations = []
    for j, at in enumerate(np.linspace(0, d[-1], 20)[1:]):
        i = np.searchsorted(d, at)
        x, y = sample(path, d, at)
        stations.append(
            rect(
                "checkpoint",
                float(x),
                float(y),
                108,
                1,
                active=j == 0,
                passed=False,
                tangent_angle=angle(path[i] - path[i - 1]),
            )
        )
    p = rect("vehicle", *path[0].tolist(), 32, 32, vx=0.0, vy=0.0, angle=angle(path[1] - path[0]))
    s.update(
        route=path.tolist(),
        entities=stations,
        player=p,
        fence=False,
        checkpoint=0,
        collisions=s.get("collisions", 0),
        lap=s.get("lap", -1) + 1,
    )


def crossed(start, end, check):
    a = check["tangent_angle"]
    origin = np.array([check["x"], check["y"]])
    side = np.array([-math.sin(a), math.cos(a)]) * 54
    p, q = origin - side, origin + side
    if min(norm(x - project(x, p, q)) for x in (start, end)) <= 16:
        return True
    return norm(end - start) > 1e-8 and min(norm(x - project(x, start, end)) for x in (p, q)) <= 16


def advance(s, rng, dx, dy, keys, action, ticks=12):
    max_speed = (400 + 100 * s.get("difficulty", 1)) * s.get("control_response", {}).get("drive_scale", 1)
    path = np.asarray(s["route"])
    direction = np.array([dx, dy]) / max(1, math.hypot(dx, dy))
    for _ in range(ticks):
        s["ticks"] += 1
        p = s["player"]
        if dx or dy:
            change = wrap(angle(direction) - p["angle"])
            p["angle"] = wrap(p["angle"] + min(0.3, max(-0.3, change)))
        start = np.array([p["x"], p["y"]])
        velocity = 0.8 * (np.array([p["vx"], p["vy"]]) + direction * (max_speed * 10 / 60))
        velocity *= max_speed / max(max_speed, norm(velocity))
        end = start + velocity / 60
        closest = project(end, path[:-1], path[1:])
        i = np.argmin(norm(end - closest))
        distance = norm(end - closest[i])
        if distance > 41.2:
            normal = (end - closest[i]) / distance
            tangent = path[i + 1] - path[i]
            tangent /= norm(tangent)
            v, w = velocity @ normal, velocity @ tangent
            redirect = (0.5 * abs(w) + 0.25 * max(0, v)) * (-1 if w < -1e-6 else 1)
            velocity = tangent * redirect - normal * max(0.35 * v, -0.5 * v)
            end = closest[i] + 40.7 * normal
            s["collisions"] += int(not s["fence"])
            s["fence"] = True
        elif distance < 37.2:
            s["fence"] = False
        p.update(x=float(end[0]), y=float(end[1]), vx=float(velocity[0]), vy=float(velocity[1]))
        checkpoint = s["entities"][s["checkpoint"]]
        if crossed(start, end, checkpoint):
            s["score"] += 1
            checkpoint.update(passed=True, active=False)
            s["checkpoint"] += 1
            if s["checkpoint"] == 19:
                setup(s, rng)
                path = np.asarray(s["route"])
            else:
                s["entities"][s["checkpoint"]]["active"] = True
