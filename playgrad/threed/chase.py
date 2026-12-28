"""A fleeing target in the default neighborhood layout."""

from math import atan2, cos, dist, pi, sin, sqrt

from playgrad.player_gradients import camera_delta

from .core import RNG, camera, clip, wrap
from .geometry import inside, move, segment_box

BOUNDS = (0, 28, 0, 28)
BOXES = [(x, z, 5.4, 5.4) for x in (8, 20) for z in (8, 20)]
BOXES += [(x, z, 3.1, 1.25) for x in (8, 20) for z in (12.25, 15.75)]
# Missing corners of the two overlapping streets.
BOXES += [(x, z, 5.0, 5.0) for x in (2.5, 25.5) for z in (2.5, 25.5)]


def neighborhood(r):
    blocks = []
    for z in (8, 20):
        for x in (8, 20):
            a, b = x + r.uniform(-0.7, 0.7), z + r.uniform(-0.7, 0.7)
            blocks.append([a, b, r.uniform(4.8, 6.0), r.uniform(4.8, 6.0)])
            blocks.append([a, b + (4.25 if z == 8 else -4.25), 3.1, 1.25])
    return blocks + [list(corner) for corner in BOXES[-4:]]


def spawn(s, r):
    for _ in range(512):
        d, a = sqrt(r.uniform(4, 36)), r.uniform(-pi, pi)
        p = [s["x"] + d * cos(a), s["z"] + d * sin(a)]
        if (
            min(p) >= 0.44
            and max(p) <= 27.56
            and not any(inside(p, box, 0.44) for box in s.get("boxes", BOXES))
        ):
            s.update(
                target=p,
                heading=r.uniform(-pi, pi),
                fleeing=d <= 3.5,
                avoid=0.0,
                start_distance=d,
            )
            s["target_visual_heading"] = s["heading"]
            if s.get("isolated"):
                r = RNG(int(r.random() * 2**32))
            s["turn"] = r.uniform(1.4, 3.2)
            if s.get("isolated"):
                s["behavior_rng"] = r.state
            return
    raise ValueError("no unblocked target")


def bearing(s):
    return atan2(s["target"][1] - s["z"], s["target"][0] - s["x"])


def visible(s):
    p = s["x"], s["z"]
    return abs(wrap(bearing(s) - s["yaw"])) < pi / 4 and not any(
        segment_box(p, s["target"], box) for box in s.get("boxes", BOXES)
    )


def reset(s, r, player=None):
    x, z = player.choice([(14, 4), (24, 14), (14, 24)]) if player else (14, 4)
    if player:
        s["isolated"] = True
    pose = player or r
    s.update(
        x=x + pose.uniform(-0.5, 0.5),
        z=z + pose.uniform(-0.5, 0.5),
        blocked=False,
        collisions=0,
        player_moving=False,
        target_moving=False,
        player_stride_ms=0.0,
        target_stride_ms=0.0,
    )
    spawn(s, r)
    if not player:
        r.random()  # legacy camera draw
    u = camera(s["seed"], s.get("camera_seed"))
    band, side = u.choice(range(3)), u.choice([-1, 0, 1])
    s["pitch"] = (0.42, 0.48, 0.54)[band] + (
        u.uniform(-0.015, 0.015) if band != 1 else 0
    )
    s["yaw"] = wrap(bearing(s) + side * u.uniform(0.10, 0.24))
    s["player_heading"] = s["yaw"]
    s["visible"] = visible(s)


def _pose(s, role, dx, dz):
    # Game.update and updateTarget use actual displacement. A wall slide
    # can differ from both the requested direction and next behavior angle.
    distance = dist((0.0, 0.0), (dx, dz))
    moving = distance > 1e-6
    s[role + "_moving"] = moving
    if moving:
        key = "player_heading" if role == "player" else "target_visual_heading"
        s[key] = atan2(dz, dx)
    stride = role + "_stride_ms"
    s[stride] = s.get(stride, 0.0) + distance * 250


def target(s, r):
    distance = dist((s["x"], s["z"]), s["target"])
    if s["fleeing"] and distance >= 4.5:
        s.update(fleeing=False, turn=r.uniform(1.4, 3.2))
    elif distance <= 3.5:
        s["fleeing"] = True
    angle = s["heading"]
    if s["fleeing"]:
        s["avoid"] = max(0.0, s["avoid"] - 1 / 60)
        if not s["avoid"]:
            angle = wrap(angle + clip(wrap(bearing(s) - angle), -0.075, 0.075))
    else:
        s["turn"] -= 1 / 60
        if s["turn"] <= 0:
            angle = wrap(angle + r.uniform(-0.7, 0.7))
            s["turn"] = r.uniform(1.4, 3.2)
    speed = (2 + s.get("difficulty", 1) * 0.5) / 60
    x, z, bx, bz = move(
        s["target"],
        (cos(angle) * speed, sin(angle) * speed),
        0.32,
        s.get("boxes", BOXES),
        BOUNDS,
    )
    _pose(s, "target", x - s["target"][0], z - s["target"][1])
    s["target"] = [x, z]
    if bx or bz:
        angle = (pi - angle if bx else angle) * (-1 if bz else 1)
        angle = wrap(angle + r.uniform(-0.22, 0.22))
        if s["fleeing"]:
            s["avoid"] = 0.45
        s["turn"] = r.uniform(1.4, 3.2)
    s["heading"] = angle


def advance(s, c, ticks, r):
    # Pre-animation snapshots have only the optical and behavior headings.
    s.setdefault("player_heading", s["yaw"])
    s.setdefault("target_visual_heading", s["heading"])
    s["yaw"], s["pitch"] = camera_delta(
        s["yaw"], s["pitch"], c.dx, c.dy, 0.14, 0.61, True
    )
    delta = c.move(s["yaw"], 6 * s.get("control_response", {}).get("move_scale", 1))
    for _ in range(ticks):
        behavior = RNG(s["behavior_rng"]) if s.get("isolated") else r
        target(s, behavior)
        if s.get("isolated"):
            s["behavior_rng"] = behavior.state
        x, z, bx, bz = move(
            (s["x"], s["z"]), delta, 0.32, s.get("boxes", BOXES), BOUNDS
        )
        _pose(s, "player", x - s["x"], z - s["z"])
        s["collisions"] += int((bx or bz) and not s["blocked"])
        s.update(x=x, z=z, blocked=bx or bz)
        if dist((x, z), s["target"]) <= 1:
            s["score"] += 1
            spawn(s, r)
    s["visible"] = visible(s)
