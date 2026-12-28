"""Seeded default duel and monastery encounters. Geometry in metres."""

from math import atan2, cos, dist, hypot, pi, sin, sqrt

from . import layouts
from .core import RNG, camera, clip, domain, wrap
from .geometry import clear, inside

# archetype, scale, windup, recovery, orbit speed, jump chance, retreat speed,
# preferred range, retreat probability
DUEL = [
    ("duelist", 1, 0.72, 0.52, 2.9, 0.14, 3.2, 1.65, 0.38),
    ("skirmisher", 0.92, 0.6, 0.48, 3.25, 0.2, 3.6, 1.95, 0.6),
    ("hopper", 0.96, 0.68, 0.52, 3.1, 0.56, 3.4, 1.8, 0.42),
]
# archetype, scale, windup, recovery, speed, strafe weight
MELEE = [
    ("raider", 1, 0.72, 0.54, 2.15, 0.18),
    ("skirmisher", 0.92, 0.6, 0.48, 2.55, 0.32),
    ("brute", 1.12, 0.86, 0.68, 1.82, 0.1),
]
ROOMS = [(0, 0, 18, 18), (-16, -2, 11, 12), (15, 2, 10, 13), (0, -17, 16, 10)]


def connected(rooms, links, gate):
    regions = list(rooms)
    for i, j, horizontal in links:
        x, z = rooms[i][:2]
        a, b = rooms[j][:2]
        if a != x:
            regions.append(
                ((x + a) / 2, z if horizontal else b, abs(a - x) + gate, gate)
            )
        if b != z:
            regions.append(
                (a if horizontal else x, (z + b) / 2, gate, abs(b - z) + gate)
            )
    return regions


def contains(s, p, radius):
    return any(
        abs(p[0] - x) <= w / 2 and abs(p[1] - z) <= d / 2 for x, z, w, d in s["regions"]
    ) and not any(inside(p, b, radius) for b in s["boxes"])


def pos(s):
    return s["x"], s["z"]


def unit(dx, dz, scale=1):
    f = scale / (hypot(dx, dz) or 1)
    return dx * f, dz * f


def sign(r):
    return -1 if r.random() < 0.5 else 1


def available(s, p):
    radius = 0.5456 if s["melee"] else 0.5
    return contains(s, p, radius) and all(dist(pos(e), p) >= 1.31 for e in s["enemies"])


def choose(s, r):
    x, z = pos(s)
    yaw = s["yaw"]
    if s["melee"]:
        a, b, c, d = s["bounds"]
        for _ in range(192):
            p = r.uniform(a + 0.5, b - 0.5), r.uniform(c + 0.5, d - 0.5)
            error = abs(wrap(atan2(p[1] - z, p[0] - x) - yaw))
            if (
                3.2 <= dist(p, (x, z)) <= 4.8
                and 0.46 * pi <= error <= 0.68 * pi
                and available(s, p)
            ):
                return p
        for i in range(len(s["anchors"])):
            p = s["anchors"][(i + s["serial"]) % len(s["anchors"])]
            if dist(p, (x, z)) > 2 and available(s, p):
                return p
    else:
        lo, hi = (2.0, 2.8) if s["spear"] else (2.9, 4.35)
        for i in range(576):
            distance = sqrt(r.uniform(lo**2, hi**2))
            angle = yaw + (
                r.uniform(0.28 * pi, 0.53 * pi) * sign(r)
                if i < 192
                else r.uniform(-pi, pi)
            )
            p = x + distance * cos(angle), z + distance * sin(angle)
            if available(s, p) and clear((x, z), p, s["boxes"], 0.34, True):
                return p
    raise ValueError("no free spawn location")


def spawn(s, r, p=None):
    ratio = (s.get("difficulty", 1) - 1) / 4
    if p is None or s["melee"] and not available(s, p):
        p = choose(s, r)
    name, scale, windup, recovery, speed, weight, *extra = r.choice(
        MELEE if s["melee"] else DUEL
    )
    if "scene_seed" in s:
        r = RNG(int(r.random() * 2**32))
    s["serial"] += 1
    e = {
        "x": p[0],
        "y": 0.0,
        "z": p[1],
        "heading": atan2(s["z"] - p[1], s["x"] - p[0]),
        "id": f"enemy_{s['serial']}",
        "radius": 0.38 * scale,
        "scale": scale,
        "archetype": name,
        "health": 3,
        "windup": windup * (1 - ratio * 0.24),
        "recovery": recovery * (1 - ratio * 0.16),
        "phase": 0.0,
        "knockback": 0.0,
        "attacks": 0,
        "hits": 0,
        "vy": 0.0,
    }
    if s["melee"]:
        e.update(
            speed=speed * (1 + ratio * 0.22) * r.uniform(0.94, 1.06),
            weight=weight,
            sign=sign(r),
            behavior=r.uniform(0.7, 1.6),
            cooldown=r.uniform(0.35, 0.78),
            combat_state="approach",
        )
    else:
        spear = s["spear"]
        e.update(
            orbit=speed * (0.6 if spear else 0.8) * (1 + ratio * 0.14),
            jump=weight + ratio * 0.1,
            retreat=extra[0] * 0.8 * (1 + ratio * 0.1),
            preferred=0 if spear else extra[1] + r.uniform(-0.08, 0.08),
            retreat_weight=extra[2] + ratio * 0.08,
            sign=sign(r),
            cooldown=r.uniform(0.35, 0.78),
            combat_state="ready",
            locomotion_state="hold",
            remaining=r.uniform(0.65, 0.95),
            evade=0 if spear else r.uniform(0.45, 0.8),
            jump_cooldown=r.uniform(0.45, 0.9),
            decision=r.uniform(1.1, 1.9) if name == "hopper" else None,
        )
    if "scene_seed" in s:
        e["behavior_rng"] = r.state
    s["enemies"].append(e)


def reset(s, r, player=None, layout=None):
    spear = s["game"] == "base_3d_duel"
    melee = s["game"] == "base_3d_melee_arena"
    pose = player or r
    legacy = RNG(s["seed"] or 0x6D2B79F5) if player else r
    if layout and not melee:
        # Isolated geometry draws advance the legacy stream before camera yaw.
        for _ in range(6 if spear else 4):
            legacy.random()
    x = pose.uniform(-0.65, 0.65)
    z = pose.uniform(5.65, 6.25) if melee else pose.uniform(6.6, 7.2)
    side = sign(player) if player and not melee else 1
    s.update(
        spear=spear,
        melee=melee,
        serial=0,
        enemies=[],
        respawns=[],
        y=0.0,
        hits=0,
        kills=0,
        damage_taken=0,
        attack_state="idle",
        phase=0.0,
        charge=0.0,
        held=False,
        dodge=0.0,
        invulnerable=0.0,
        dodge_cooldown=0.0,
        stagger=0.0,
        knockback=0.0,
        x=x,
        z=z * side,
        yaw=-pi / 2 * side + legacy.uniform(-0.14, 0.14),
    )
    legacy.random()  # legacy pitch draw before the starter
    if melee:
        s.update(
            bounds=[-21.5, 20, -22, 9],
            boxes=[b[:] for b in layouts.MELEE_ARENA],
            anchors=[[x + u, z - u] for x, z, *_ in ROOMS for u in (0, -1.8, 1.8)],
            regions=[
                list(b)
                for b in connected(
                    ROOMS, [(0, 1, 1), (0, 2, 1), (0, 3, 0), (1, 3, 0), (2, 3, 0)], 4.2
                )
            ],
        )
        distance = r.uniform(3.1, 3.7)
        a = s["yaw"] + sign(r) * r.uniform(0.43 * pi, 0.56 * pi)
    else:
        w, d, cross = (12, 11, 6) if spear else (13.25, 10, 4.5)
        s.update(
            bounds=[-w, w, -d, d],
            regions=[[0, 0, 14, d * 2], [0, 0, w * 2, cross * 2]],
            boxes=[b[:] for b in (layouts.DUEL if spear else layouts.DUEL_PRECISION)],
        )
        distance = r.uniform(2.2, 2.8) if spear else r.uniform(2.9, 3.5)
        a = s["yaw"] + sign(r) * r.uniform(0.045 * pi, 0.135 * pi)
    if layout:
        from playgrad.player_layouts import arena

        arena(s, layout)
    spawn(s, r, (s["x"] + distance * cos(a), s["z"] + distance * sin(a)))
    cam = camera(s["seed"], s.get("camera_seed"))
    if melee:
        for _ in range(1 + int((s.get("difficulty", 1) - 1) / 2)):
            spawn(s, r)
        mirror = sign(
            RNG(s["scene_seed"] ^ 0x6D697232)
            if player
            else domain(s["seed"], "scene", 0x6D697232)
        )
        if mirror < 0:
            s["x"] *= -1
            s["bounds"][:2] = [-s["bounds"][1], -s["bounds"][0]]
            for p in s["boxes"] + s["regions"] + s["anchors"]:
                p[0] *= -1
            for e in s["enemies"]:
                e.update(x=-e["x"], heading=wrap(pi - e["heading"]), sign=-e["sign"])
        band, side = cam.choice([0, 1, 2]), cam.choice([-1, 0, 1])
        s["pitch"] = [0.43, 0.47, 0.51][band] + (
            cam.uniform(-0.015, 0.015) if band != 1 else 0
        )
        search = side and cam.random() < 0.25
        offset = (
            mirror
            * side
            * (cam.uniform(1.15, 1.55) if search else cam.uniform(0.12, 0.26))
        )
    else:
        side, height = cam.choice([-1, 0, 1]), cam.choice([-1, 0, 1])
        offset = side * cam.uniform(0.12, 0.28)
        target_y = 1.64 * 0.78 * s["enemies"][0]["scale"]
        s["pitch"] = clip(
            atan2(target_y - 1.48 * s.get("height_scale", 1.0), distance)
            - s.get("pitch_offset", 0.0)
            + height * cam.uniform(0.06, 0.12),
            -0.62,
            0.68,
        )
    enemy = s["enemies"][0]
    s["yaw"] = wrap(atan2(enemy["z"] - s["z"], enemy["x"] - s["x"]) + offset)
