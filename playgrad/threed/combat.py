"""Depot combat, with swept projectile impacts, reloads, jumping and patrols."""

from math import atan2, cos, dist, hypot, pi, sin

from .core import RNG, behavior_rng, camera, clip, wrap
from .encounters import connected, contains, pos, sign, unit
from .geometry import inside, move, path, ray_ball, ray_box
from .layouts import COMBAT_ARENA

DT = 1 / 60
ROOMS = [(0, -2, 14, 12), (-13, -12, 10, 14), (13, -12, 10, 10), (0, -24, 14, 12)]
PATROL = [(0, -5.8), (-1.4, -6.6), (1.6, -6.9), (0.6, -4.9)] + [
    (x, z + d) for x, z, *_ in ROOMS[1:] for d in (-1.7, 1.7)
]


def target(s):
    return s["x"], s["y"] + 0.88, s["z"]


def clear(s, p, q):
    distance = dist(p, q)
    v = [(b - a) / (distance or 1) for a, b in zip(p, q)]
    return all(ray_box(p, v, b, 0.01) >= distance - 0.03 for b in s["boxes"])


def goal(s, e):
    if contains(s, pos(s), 0.43):
        return pos(s)
    choices = []
    for box in s["boxes"]:
        if inside(pos(s), box, 0.43):
            x, z, w, d, _ = box
            a, b = x - w / 2, x + w / 2
            c, h = z - d / 2, z + d / 2
            choices.extend((u, clip(s["z"], c, h)) for u in (a - 0.45, b + 0.45))
            choices.extend((clip(s["x"], a, b), v) for v in (c - 0.45, h + 0.45))
    return min(
        (p for p in choices if contains(s, p, 0.43)),
        key=lambda p: (round(dist(p, pos(s)), 5), dist(p, pos(e))),
        default=pos(e),
    )


def navigate(s, e):
    return path(
        pos(e),
        goal(s, e),
        s["boxes"],
        0.43,
        [tuple(p[:2]) for p in s.get("rooms", ROOMS)],
        lambda p, r: contains(s, p, r),
        s["regions"],
    )


def spawn_point(s, r, initial):
    def free(x, z):
        return contains(s, (x, z), 0.51) and all(
            dist((x, z), pos(e)) >= 1.06 for e in s["enemies"]
        )

    patrol_points = s.get("patrol", PATROL)
    if initial:
        x, z = patrol_points[s["serial"] % len(patrol_points)]
        for _ in range(24):
            p = x + r.uniform(-0.65, 0.65), z + r.uniform(-0.25, 0.25)
            if free(*p):
                return p
    for i in range(80):
        a, d = r.uniform(-pi, pi), r.uniform(6, 10.5)
        x, z = s["x"] + d * cos(a), s["z"] + d * sin(a)
        if free(x, z) and (
            clear(s, (x, 0.78, z), target(s))
            or i >= 64
            and navigate(s, {"x": x, "z": z})
        ):
            return x, z
    return min(
        (p for p in patrol_points if free(*p) and dist(pos(s), p) > 2),
        key=lambda p: abs(dist(pos(s), p) - 7),
    )


def difficulty_ratio(s):
    return (s.get("difficulty", 1) - 1) / 4


def interval(s, r):
    ratio = difficulty_ratio(s)
    return r.uniform(1.85 - 0.75 * ratio, 2.6 - 1.05 * ratio)


def spawn(s, r, initial=False):
    x, z = spawn_point(s, r, initial)
    if "scene_seed" in s:
        r = RNG(int(r.random() * 2**32))
    s["serial"] += 1
    s["enemies"].append(
        {
            "id": f"enemy_{s['serial']}",
            "x": x,
            "y": 0.78,
            "z": z,
            "radius": 0.43,
            "health": 1,
            "sign": sign(r),
            "fire": r.uniform(0.65, 0.65 + interval(s, r)),
            "repath": 0,
            "route": None,
            "shots_fired": 0,
            "direction_changes": 0,
        }
    )
    if "scene_seed" in s:
        s["enemies"][-1]["behavior_rng"] = r.state


def reset(s, r, player=None, layout=None):
    player = player or RNG((s["seed"] + 0x9E3779B9) & 0xFFFFFFFF or 0x6D2B79F5)
    regions = connected(
        ROOMS, [(0, 1, 1), (0, 2, 1), (1, 3, 0), (2, 3, 0), (0, 3, 1)], 3.8
    )
    s.update(
        x=player.uniform(-0.35, 0.35),
        z=0.9 + player.uniform(-0.25, 0.25),
        y=0.0,
        vy=0.0,
        grounded=True,
        serial=0,
        enemies=[],
        respawns=[],
        magazine_ammo=30,
        reserve_ammo=90,
        reload=0.0,
        cooldown=0.0,
        shots_fired=0,
        damage_taken=0,
        projectiles=[],
        projectile_id=0,
        collisions=0,
        boxes=[b[:] for b in COMBAT_ARENA],
        bounds=[-18, 18, -30, 4],
        regions=[list(p) for p in regions],
    )
    if layout:
        from playgrad.player_layouts import arena

        arena(s, layout)
    for _ in range(min(4, int(s.get("difficulty", 1) + 0.5))):
        spawn(s, r, initial=True)
    e = min(
        s["enemies"],
        key=lambda e: hypot(
            atan2(e["x"] - s["x"], s["z"] - e["z"]), atan2(-0.57, dist(pos(s), pos(e)))
        ),
    )
    yaw = atan2(e["x"] - s["x"], s["z"] - e["z"])
    pitch = atan2(-0.57, dist(pos(s), pos(e)))
    cam = camera(s["seed"], s.get("camera_seed"))
    s.update(
        yaw=wrap(yaw + cam.choice([-1, 0, 1]) * cam.uniform(0.12, 0.28)),
        pitch=pitch + cam.choice([-1, 0, 1]) * cam.uniform(0.06, 0.12),
    )


def shot(s, x, y, z, yaw, pitch, player):
    dx, dy, dz = sin(yaw) * cos(pitch), sin(pitch), -cos(yaw) * cos(pitch)
    offset = 0.42 if player else 0.5
    s["projectile_id"] += 1
    s["projectiles"].append(
        {
            "id": s["projectile_id"],
            "owner": "player" if player else "enemy",
            "x": x + offset * dx,
            "y": y + (0.42 * dy if player else 0),
            "z": z + offset * dz,
            "direction": [dx, dy, dz],
            "life": 3.2,
        }
    )


def player(s, c):
    s["cooldown"] = max(0, s["cooldown"] - DT)
    if s["reload"]:
        s["reload"] = max(0, s["reload"] - DT)
        if not s["reload"]:
            rounds = min(30 - s["magazine_ammo"], s["reserve_ammo"])
            s["magazine_ammo"] += rounds
            s["reserve_ammo"] -= rounds
    if c.forward or c.horizontal:
        speed = 5 * s.get("control_response", {}).get("move_scale", 1)
        delta = c.move(s["yaw"] - pi / 2, speed / hypot(c.forward, c.horizontal))
        obstacles = [b for b in s["boxes"] if s["y"] < b[4] - 1e-5]
        s["x"], s["z"], bx, bz = move(pos(s), delta, 0.3, obstacles, s["bounds"])
        s["collisions"] += int(bx or bz)
    floor = max(
        (b[4] for b in s["boxes"] if s["y"] >= b[4] - 1e-5 and inside(pos(s), b, 0.3)),
        default=0.0,
    )
    s["y"] += s["vy"] * DT - 9 * DT**2
    s["vy"] -= 18 * DT
    s["grounded"] = s["vy"] <= 0 and s["y"] <= floor + 1e-5
    if s["grounded"]:
        s.update(y=floor, vy=0.0)


def patrol(s, e, r):
    ratio = difficulty_ratio(s)
    speed = (1.55 + ratio * 1.45) * DT
    delta = e["sign"] * speed, 0
    if not clear(s, (e["x"], 0.78, e["z"]), target(s)) or dist(pos(s), pos(e)) > 11.5:
        e["repath"] -= DT
        # An exhausted valid path stays valid until the next repath timer.
        # Only a failed search retries on the next tick.
        if e["repath"] <= 0 or e["route"] is None:
            route = navigate(s, e)
            e.update(route=[list(p) for p in route[1:]] if route else None, repath=0.6)
        while e["route"] and dist(e["route"][0], pos(e)) < 0.22:
            e["route"].pop(0)
        if e["route"]:
            x, z = e["route"][0]
            delta = unit(x - e["x"], z - e["z"], min(speed, dist((x, z), pos(e))))
    else:
        e["repath"] = 0
    e["x"], e["z"], bx, bz = move(pos(e), delta, 0.43, s["boxes"], s["bounds"])
    if bx or bz:
        e.update(
            sign=-e["sign"], repath=0, direction_changes=e["direction_changes"] + 1
        )
    e["fire"] -= DT
    if e["fire"] > 0:
        return
    if not clear(s, (e["x"], 0.78, e["z"]), target(s)):
        e["fire"] = r.uniform(0.22, 0.4)
        return
    yaw = atan2(s["x"] - e["x"], e["z"] - s["z"])
    pitch = atan2(s["y"] + 0.1, max(0.01, dist(pos(s), pos(e))))
    if r.random() < 0.25 + ratio * 0.25:
        yaw += r.uniform(-0.008, 0.008)
        pitch += r.uniform(-0.006, 0.006)
    else:
        error = 0.16 - ratio * 0.06
        yaw += sign(r) * r.uniform(error, 0.5 - ratio * 0.2)
        pitch += r.uniform(-error / 2, error / 2)
    shot(s, e["x"], 0.78, e["z"], yaw, pitch, False)
    e.update(shots_fired=e["shots_fired"] + 1, fire=interval(s, r))


def fly(s, b, r):
    player = b["owner"] == "player"
    speed, radius = (
        (1.0, 0.09) if player else ((6 + 2.2 * difficulty_ratio(s)) * DT, 0.11)
    )
    p, v = (b["x"], b["y"], b["z"]), b["direction"]
    wall = min(ray_box(p, v, box, radius) for box in s["boxes"])
    if player:
        nearest = None
        limit = min(wall, speed)
        for e in s["enemies"]:
            hit = min(
                ray_ball(p, v, (e["x"], h, e["z"]), size + radius)
                for h, size in ((0.78, 0.43), (1.25, 0.24))
            )
            if hit <= limit and (nearest is None or hit < limit):
                nearest, limit = e, hit
        if nearest is not None:
            s["enemies"].remove(nearest)
            s["score"] += 1
            s["respawns"].append(behavior_rng(nearest, r).uniform(0.7, 1.1))
            return False
    elif ray_ball(p, v, target(s), 0.48 + radius) <= min(wall, speed):
        s["damage_taken"] += 1
        return False
    b["x"], b["y"], b["z"] = (x + speed * u for x, u in zip(p, v))
    b["life"] -= DT
    return (
        wall > speed
        and b["life"] > 0
        and -1 <= b["y"] <= 5
        and -19 <= b["x"] <= 19
        and -31 <= b["z"] <= 5
    )


def advance(s, c, ticks, r):
    c.look(s, 1)
    s["pitch"] = min(0.9, s["pitch"])
    if (
        "e" in c.keys
        and s["magazine_ammo"] < 30
        and s["reserve_ammo"]
        and not s["reload"]
    ):
        s["reload"] = 0.75
    if c.keys & {" ", "space"} and s["grounded"]:
        s.update(
            vy=6.8 * s.get("control_response", {}).get("jump_scale", 1), grounded=False
        )
    if (
        (c.click == "left" or c.held == "left")
        and s["cooldown"] <= 1e-6
        and not s["reload"]
        and s["magazine_ammo"]
    ):
        shot(s, s["x"], s["y"] + 1.27, s["z"], s["yaw"], s["pitch"], True)
        s.update(
            shots_fired=s["shots_fired"] + 1,
            magazine_ammo=s["magazine_ammo"] - 1,
            cooldown=0.1,
        )
        if not s["magazine_ammo"] and s["reserve_ammo"]:
            s["reload"] = 0.75
    for _ in range(ticks):
        player(s, c)
        for e in s["enemies"]:
            behavior = behavior_rng(e, r)
            patrol(s, e, behavior)
            if "behavior_rng" in e:
                e["behavior_rng"] = behavior.state
        s["projectiles"] = [b for b in s["projectiles"] if fly(s, b, r)]
        pending = s["respawns"]
        s["respawns"] = [t - DT for t in pending if t > DT]
        for _ in range(len(pending) - len(s["respawns"])):
            spawn(s, r)
