"""Spear, precision sword and monastery combat, with fixed 60 Hz transitions."""

from math import asin, atan2, cos, dist, hypot, pi, sin

from playgrad.player_gradients import camera_delta

from .core import behavior_rng, clip, wrap
from .encounters import contains, pos, sign, spawn, unit
from .encounters import reset as initialize
from .geometry import clear, look, move, path, ray_ball, ray_box, visible

DT = 1 / 60


def reduce_time(s, *keys):
    for key in keys:
        s[key] = max(0.0, s[key] - DT)


def sector(origin, target, facing, reach, angle, radius):
    d = dist(pos(origin), pos(target))
    a = atan2(target["z"] - origin["z"], target["x"] - origin["x"])
    return (
        d <= radius
        or d - radius <= reach
        and abs(wrap(a - facing)) <= angle + asin(radius / d)
    )


def unobstructed(s, e):
    a, b = (0.78, 0.78) if s["melee"] else (0.92, e["y"] + 1.64 * 0.78 * e["scale"])
    return visible((e["x"], b, e["z"]), (s["x"], a, s["z"]), s["boxes"])


def aim_hit(s, e):
    if s["melee"]:
        return sector(s, e, s["yaw"], 1.48, pi / 3, e["radius"]) and unobstructed(s, e)
    # Nearest intersection with the cylinder or either spherical cap.
    p, v = (s["x"], 1.48, s["z"]), look(s)
    r = 0.4 * e["scale"]
    lo, hi = e["y"] + r, e["y"] + 1.64 * e["scale"] - r
    t = ray_ball(pos(s), (cos(s["yaw"]), sin(s["yaw"])), pos(e), r) / cos(s["pitch"])
    if not lo <= p[1] + v[1] * t <= hi:
        t = min(ray_ball(p, v, (e["x"], h, e["z"]), r) for h in (lo, hi))
    reach, margin = (2.625, 0.025) if s["spear"] else (1.55, 0.001)
    return t <= reach and all(ray_box(p, v, b) > t - margin for b in s["boxes"])


def strike(s, r):
    for e in s["enemies"]:
        if e["id"] in s["connected"] or not aim_hit(s, e):
            continue
        s["connected"].append(e["id"])
        e.update(
            health=e["health"] - 1,
            combat_state="stagger",
            phase=0.28,
            knockback=0.18,
            push=list(unit(e["x"] - s["x"], e["z"] - s["z"])),
            return_distance=min(dist(pos(s), pos(e)), 2.585 + e["radius"]),
        )
        s["hits"] += 1
        if e["health"] <= 0:
            s["kills"] += 1
            behavior = behavior_rng(e, r)
            s["respawns"].append(
                behavior.uniform(0.7, 1.2)
                if s["melee"]
                else behavior.uniform(0.45, 0.8)
            )
    s["enemies"] = [e for e in s["enemies"] if e["health"]]


def attack(s, r):
    free = not s["dodge"] and not s["stagger"]
    if s["spear"] and not s["held"]:
        if s["charge"] >= 0.4 - 1e-6 and s["attack_state"] == "idle" and free:
            s.update(attack_state="thrust", phase=0.12, connected=[])
            strike(s, r)
        s["charge"] = 0.0
    reduce_time(s, "phase")
    if s["attack_state"] == "windup" and not s["phase"]:
        s.update(attack_state="active", phase=0.03)
    if s["attack_state"] == "active":
        strike(s, r)
    if not s["phase"]:
        if s["attack_state"] in ("thrust", "active"):
            s.update(attack_state="recovery", phase=0.22 if s["spear"] else 0.075)
        else:
            s["attack_state"] = "idle"
    if s["spear"] and s["held"]:
        s["charge"] = (
            min(0.4, s["charge"] + DT) if free and s["attack_state"] == "idle" else 0.0
        )


def player(s, c):
    reduce_time(s, "dodge", "dodge_cooldown", "invulnerable", "stagger")
    if s["knockback"]:
        delta = [u * 3.4 * DT for u in s["push"]]
        reduce_time(s, "knockback")
    elif s["dodge"]:
        delta = [u * 10.5 * DT for u in s["direction"]]
    else:
        speed = (
            0.35
            if s["stagger"]
            else (0.62 if not s["spear"] and s["attack_state"] != "idle" else 1)
        )
        speed *= s.get("control_response", {}).get("move_scale", 1)
        delta = c.move(s["yaw"], 5 * speed / max(1, hypot(c.forward, c.horizontal)))
    circles = [(*pos(e), e["radius"] + 0.08) for e in s["enemies"]]
    old = pos(s)
    s["x"], s["z"], _, _ = move(old, delta, 0.34, s["boxes"], s["bounds"], circles)
    if old == pos(s):
        s["dodge"] = 0.0


def walk(s, e, delta, limit=None):
    x, z, bx, bz = move(pos(e), delta, e["radius"], s["boxes"], s["bounds"])
    if (
        limit is not None
        and dist((x, z), pos(s)) > max(limit, dist(pos(e), pos(s))) + 1e-6
    ):
        return False
    if dist((x, z), pos(s)) < 0.42 + e["radius"] or (x, z) == pos(e):
        return False
    for other in s["enemies"]:
        if (
            e is not other
            and dist(pos(other), (x, z)) < e["radius"] + other["radius"] + 0.12
        ):
            return False
    e.update(x=x, z=z)
    return not bx and not bz


def navigate(s, e, radius, anchors):
    """Follow a cached visibility-graph route when direct approach is obstructed."""
    if clear(pos(e), pos(s), s["boxes"], radius):
        e["route"] = None
        return None
    if e.get("route") is None or s["elapsed_ms"] >= e["repath"]:
        goal = pos(s)
        if not contains(s, goal, radius):
            a = atan2(e["z"] - s["z"], e["x"] - s["x"])
            for i in range(8):
                angle = a + i * pi / 4
                p = s["x"] + 0.85 * cos(angle), s["z"] + 0.85 * sin(angle)
                if contains(s, p, radius) and clear(p, goal, s["boxes"], 0.02):
                    goal = p
                    break
        route = path(
            pos(e),
            goal,
            s["boxes"],
            radius,
            [tuple(p) for p in anchors],
            lambda p, r: contains(s, p, r),
            s["regions"],
        )
        e.update(route=[list(p) for p in route[1:]], repath=s["elapsed_ms"] + 550)
    while e["route"] and dist(pos(e), e["route"][0]) < 0.18:
        e["route"].pop(0)
    return e["route"][0] if e["route"] else pos(e)


def approach(s, e, r):
    target = navigate(s, e, e["radius"], s["anchors"][::3])
    speed = e["speed"] * DT
    if target is not None:
        walk(
            s,
            e,
            unit(
                target[0] - e["x"], target[1] - e["z"], min(speed, dist(target, pos(e)))
            ),
        )
        return
    e["behavior"] -= DT
    if e["behavior"] <= 0:
        e.update(sign=sign(r), behavior=r.uniform(0.65, 1.55))
    x, z = unit(s["x"] - e["x"], s["z"] - e["z"])
    radial = -0.7 if dist(pos(e), pos(s)) < 1 else 1
    tangent = e["sign"] * e["weight"]
    dx, dz = x * radial - z * tangent, z * radial + x * tangent
    for other in s["enemies"]:
        d = dist(pos(other), pos(e))
        if 0 < d < 1.15:
            a, b = unit(e["x"] - other["x"], e["z"] - other["z"], (1.15 - d) * 0.7)
            dx += a
            dz += b
    if not walk(s, e, unit(dx, dz, speed)):
        e.update(sign=-e["sign"], behavior=r.uniform(0.35, 0.75))
        walk(s, e, (-z * e["sign"] * speed, x * e["sign"] * speed))


def locomotion(s, e, r, mode, time):
    prev = e["locomotion_state"]
    if mode == "jump_reposition" and (e["vy"] or e["jump_cooldown"]):
        mode = "orbit"
    if mode == prev == "orbit":
        mode, time = "hold", r.uniform(0.24, 0.38)
    if mode == "orbit":
        time = min(time, dist(pos(s), pos(e)) * pi / 4 / e["orbit"])
    e.update(locomotion_state=mode, remaining=time)
    if prev != mode:
        if mode == "jump_reposition":
            e.update(vy=4.8, jump_cooldown=r.uniform(1.15, 1.8))
        if mode.endswith("retreat"):
            e["evade"] = r.uniform(0.7, 1.15)


def choose(s, e, r, hit=False):
    d = dist(pos(e), pos(s))
    evade = not s["spear"] and not e["evade"]
    if not s["spear"] and d > 3.15:
        return locomotion(s, e, r, "hold", r.uniform(0.45, 0.75))
    roll = r.random()
    if hit:
        if roll < e["jump"]:
            mode, time = "jump_reposition", r.uniform(0.58, 0.82)
        elif s["spear"]:
            e["sign"] = sign(r)
            mode, time = "orbit", r.uniform(0.36, 0.58)
        elif roll < e["jump"] + 0.58:
            mode, time = "diagonal_retreat", r.uniform(0.36, 0.58)
        else:
            mode, time = "retreat", r.uniform(0.28, 0.46)
    elif d < 1.08 and evade:
        mode, time = "diagonal_retreat", r.uniform(0.32, 0.52)
    elif not e["jump_cooldown"] and roll < e["jump"] * 0.42:
        mode, time = "jump_reposition", r.uniform(0.58, 0.82)
    elif evade and roll < e["jump"] * 0.42 + e["retreat_weight"] * 0.35:
        mode, time = "diagonal_retreat", r.uniform(0.36, 0.6)
    elif roll < 0.72:
        e["sign"] = sign(r)
        mode, time = "orbit", r.uniform(0.58, 1.05)
    else:
        mode, time = "hold", r.uniform(0.42, 0.78)
    locomotion(s, e, r, mode, time)


def footwork(s, e, r):
    x, z = unit(s["x"] - e["x"], s["z"] - e["z"])
    d = dist(pos(s), pos(e))
    if e.get("locomotion_state") == "return":
        excess = d - e["return_distance"]
        if excess <= 0.025:
            choose(s, e, r)
        else:
            walk(s, e, unit(x, z, min(2.4 * DT, excess)))
        return
    if e.get("decision") is not None:
        reduce_time(e, "decision")
        if d <= 3.1 and not (e["decision"] or e["vy"] or e["jump_cooldown"]):
            e["decision"] = r.uniform(1.8, 2.8)
            locomotion(s, e, r, "jump_reposition", r.uniform(0.62, 0.82))
    ready = s["melee"] or not e["vy"] and e["locomotion_state"] in ("hold", "orbit")
    if ready and d <= 1.52 and not e["cooldown"] and unobstructed(s, e):
        e.update(combat_state="windup", phase=e["windup"], applied=False)
        return
    if s["melee"]:
        return approach(s, e, r)
    reduce_time(e, "remaining")
    if not e["remaining"] or e["locomotion_state"] == "jump_reposition" and not e["vy"]:
        choose(s, e, r)
    mode = e["locomotion_state"]
    if mode == "hold":
        return
    speed = e["retreat" if mode.endswith("retreat") else "orbit"] * DT
    for attempt in range(2):
        if s["spear"]:
            # A blocked first attempt can still advance on one axis. Start
            # the reverse sweep at that updated position.
            radius = min(dist(pos(s), pos(e)), 2.585 + e["radius"])
            a = atan2(e["z"] - s["z"], e["x"] - s["x"]) - e["sign"] * speed / radius
            delta = (
                s["x"] + cos(a) * radius - e["x"],
                s["z"] + sin(a) * radius - e["z"],
            )
        else:
            radial, tangent = (
                {
                    "orbit": (-0.52 if d < e["preferred"] - 0.22 else 0, 1),
                    "retreat": (-1, 0),
                    "diagonal_retreat": (-0.72, 0.7),
                    "jump_reposition": (-0.24, 0.9),
                }[mode]
                if not attempt
                else (0, 1)
            )
            tangent *= e["sign"]
            delta = unit(x * radial - z * tangent, z * radial + x * tangent, speed)
        if walk(s, e, delta, 2.585 + e["radius"] if s["spear"] else None):
            return
        if not attempt:
            e["sign"] *= -1
    locomotion(s, e, r, "hold", r.uniform(0.4, 0.7))


def enemy(s, e, r):
    phase = e["combat_state"]
    reduce_time(e, "cooldown", "phase")
    if not s["melee"]:
        reduce_time(e, "jump_cooldown", "evade")
        if e["vy"] or e["y"]:
            e["vy"] -= 12.5 * DT
            e["y"] += e["vy"] * DT
            if e["y"] <= 0:
                e.update(y=0.0, vy=0.0)
    turn = (2.2 if phase == "windup" else 4.5) * DT
    a = atan2(s["z"] - e["z"], s["x"] - e["x"])
    e["heading"] = wrap(e["heading"] + clip(wrap(a - e["heading"]), -turn, turn))
    if e["knockback"]:
        walk(s, e, [u * 3.2 * DT for u in e["push"]])
        reduce_time(e, "knockback")
    if phase in ("ready", "approach"):
        return footwork(s, e, r)
    if phase == "active" and not e["applied"]:
        e.update(applied=True, attacks=e["attacks"] + 1)
        if (
            not s["invulnerable"]
            and sector(e, s, e["heading"], 1.36, 0.28 * pi, 0.34)
            and unobstructed(s, e)
        ):
            e["hits"] += 1
            s.update(
                damage_taken=s["damage_taken"] + 1,
                stagger=0.18,
                knockback=0.14,
                charge=0.0,
                push=list(unit(s["x"] - e["x"], s["z"] - e["z"])),
            )
    if e["phase"]:
        return
    if phase == "windup":
        e.update(combat_state="active", phase=0.16)
    elif phase == "active":
        e.update(combat_state="recovery", phase=e["recovery"])
    else:
        hit = phase == "stagger"
        e.update(
            combat_state="approach" if s["melee"] else "ready",
            cooldown=r.uniform(0.28, 0.52) if hit else r.uniform(0.24, 0.5),
        )
        if hit and s["spear"] and dist(pos(s), pos(e)) > e["return_distance"] + 0.025:
            locomotion(s, e, r, "return", 0)
        elif not s["melee"]:
            choose(s, e, r, hit)


def advance(s, c, ticks, r):
    limits = (.22, .54, True) if s["melee"] else (-.62, .68, False)
    s["yaw"], s["pitch"] = camera_delta(s["yaw"], s["pitch"], c.dx, c.dy, *limits)
    if c.keys & {"space", " "} and not (s["dodge_cooldown"] or s["stagger"]):
        direction = (
            unit(*c.move(s["yaw"], 1))
            if c.forward or c.horizontal
            else (cos(s["yaw"]), sin(s["yaw"]))
        )
        s.update(
            direction=list(direction),
            dodge=0.28,
            dodge_cooldown=1.05,
            invulnerable=0.28,
            charge=0.0,
        )
        if not s["spear"]:
            s.update(attack_state="idle", phase=0.0)
    s["held"] = c.held == "left"
    if (
        (
            not s["spear"]
            and (s["held"] or c.click == "left")
            and s["attack_state"] == "idle"
        )
        and not s["dodge"]
        and not s["stagger"]
    ):
        s.update(attack_state="windup", phase=0.045, connected=[])
    for _ in range(ticks):
        if s["melee"]:
            s["elapsed_ms"] = s.get("elapsed_ms", 0.0) + DT * 1000
        player(s, c)
        attack(s, r)
        for e in s["enemies"]:
            behavior = behavior_rng(e, r)
            enemy(s, e, behavior)
            if "behavior_rng" in e:
                e["behavior_rng"] = behavior.state
        pending = s["respawns"]
        s["respawns"] = [t - DT for t in pending if t > DT]
        for _ in range(len(pending) - len(s["respawns"])):
            spawn(s, r)
    s["score"] = s["hits"] + int(not s["spear"]) * s["kills"] - 0.5 * s["damage_taken"]


def reset(s, r, player=None, layout=None):
    initialize(s, r, player, layout)
