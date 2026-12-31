"""Trot to the wall, then jump at it.

Each leg is steered as a foot, not as two motors: the controller picks where the foot should be relative to its hip, along the level's x and y, solves the
two-link leg for the thigh and shin angles, and turns the angle errors into motor speeds. Heights are measured in the level, not in the torso, so the legs
also keep the torso flat. The clock sets the stride and the speed of the torso shifts both feet. The front leg takes shorter steps: a front foot that trails
too far folds under the body, which then rolls over it. That is how the rare losses happen. Walking alone ends with the feet at the goal and the nose a few
centimetres short, so there both legs gather under the body and push back together, again and again until the nose touches.
"""
import math

import numpy as np

PARAMS = dict(
    period=9.8, stance=.61, apart=.5,        # decisions per stride, share of it on the ground, delay of the front leg as a share of a stride
    reach=(.225, .17), height=(.47, .42),     # half a step and the hip height, back and front leg
    lift=.11,                                # how high a returning foot is raised
    speed=1.35, brake=.14,                    # both feet land further forward when the torso is faster than this, further back when it is slower
    gain=55.,                                 # motor speed per radian of angle error, 1/s
    near=.2, gather=6, push=6,                # distance from the nose to the goal where jumping starts, decisions spent gathering and pushing
    crouch=(.05, -.38), shove=((-.3, -.55), (-.15, -.35)))  # foot from hip while gathering, and at the end of the push for the back and front leg
WINS = .7  # the gait is chaotic and its numbers were chosen on these 16 cases. On 51 fresh ones it won 45 in PlayGrad
TORSO, TOP = 5, 18.
LEGS = ((4, 6, 1), (9, 10, -1))  # thigh, shin, and the side the knee points to


def leg(level, thigh, shin):
    """From the drawing: the hip on the torso, both link lengths, and each link's direction (0 = straight down) at body angle 0."""
    hip, knee = (next(j for j in level.joints if {j.a, j.b} == pair) for pair in ({TORSO, thigh}, {thigh, shin}))
    ankle = next(j for j in level.joints if j.fixed and j.a == shin)
    on_torso, on_thigh = (hip.at_a, hip.at_b) if hip.a == TORSO else (hip.at_b, hip.at_a)
    foot, bend = level.body(ankle.b), level.body(ankle.b).start[2] - level.body(shin).start[2]
    x, y = -ankle.at_b[0], min(c[1] for c in foot.corners) - ankle.at_b[1]  # from the ankle to the middle of the sole
    sole = ankle.at_a[0] + x * math.cos(bend) - y * math.sin(bend), ankle.at_a[1] + x * math.sin(bend) + y * math.cos(bend)
    links = np.subtract(knee.at_a, on_thigh), np.subtract(sole, knee.at_b)
    return on_torso, [math.hypot(*d) for d in links], [math.atan2(d[0], -d[1]) for d in links]


def act(t, q, v, level, memory, p):
    if not memory:
        memory.update(legs=[leg(level, a, b) for a, b, _ in LEGS], jump=0)
    goal = level.of("goal")[0]
    nose = q[TORSO, 0] + math.cos(q[TORSO, 2]) * max(c[0] for c in level.body(TORSO).corners)
    gap = goal.start[0] + min(c[0] for c in goal.corners) - nose
    memory["jump"] = memory["jump"] + 1 if gap < p.near else 0
    beat = (memory["jump"] - 1) % (p.gather + p.push)
    u = np.zeros(6)
    for i, ((thigh, shin, side), (_, (a, b), offsets)) in enumerate(zip(LEGS, memory["legs"])):
        phase = (t / p.period + i * p.apart) % 1
        if memory["jump"]:
            x, y = p.crouch if beat < p.gather else p.shove[i]
        else:
            back = max(0, phase - p.stance) / (1 - p.stance)
            x = p.reach[i] * (1 - 2 * phase / p.stance if not back else -math.cos(math.pi * back)) + p.brake * (v[TORSO, 0] - p.speed)
            y = p.lift * math.sin(math.pi * back) - p.height[i]
        far = min(max(math.hypot(x, y), abs(a - b) + .02), a + b - .01)
        upper = math.atan2(x, -y) + side * math.acos((a * a + far * far - b * b) / (2 * a * far))
        lower = upper - side * (math.pi - math.acos((a * a + b * b - far * far) / (2 * a * b)))
        upper, lower = upper - offsets[0], lower - offsets[1]
        hip = p.gain * (upper - q[thigh, 2]) / TOP
        u[0 if i else 1] = hip if i else -hip  # the back hip motor is drawn the other way round
        u[3 if i else 2] = p.gain * (lower - upper - q[shin, 2] + q[thigh, 2]) / TOP
    return np.clip(u, -1, 1)
