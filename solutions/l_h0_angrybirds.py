"""The floor is the goal, and a green plank lies on two pillars above it. A motor swings an arm clockwise over a hub, with a ball on the arm. The ball is the
only thing that can reach the pillars, and there is one shot.

A shot from the far end of the arm is a lob. It comes down steeply at about 2 units/s sideways, and the pillars then fall over like dominoes and carry the plank
down on top of them, so it does not touch the floor. A flat, quicker hit on the head of the left pillar works: the pillar is knocked out from under the plank,
whose left end drops to the floor. The ball flies flat only if it leaves from above the hub, so:
1. Tilt the arm a little and let the ball roll in toward the hub. This also gives it speed to the right and removes the effect of the first few decisions.
2. When it is close enough, swing at full power. The ball goes over the hub in front of the arm.
3. At every decision compute where the ball would hit the pillar if it flew freely from now on. Push just enough for the wanted height, then stop the arm."""
import math

import numpy as np

PARAMS = dict(tilt=.3,      # angle of the arm while the ball rolls in, in rad. If steeper, the ball leaves the arm too early to be corrected
              start=.55,    # swing when the ball is this close to the hub, measured along the arm
              height=1.11)  # wanted height of the ball's centre when it touches the left pillar, whose top is at 1.15. 1.09 to 1.12 suits both games
# After a good hit the fall of the loose pillars is still sensitive to tiny differences. In 48 other random openings PlayGrad's version won 36, the original 48.
WINS = .75
ARM, PILLAR, PLANK, HUB, BALL = 4, 5, 7, 12, 13
DT = 1 / 30           # one decision, in s
STIFFNESS = 90.       # Kinetix motor: angular acceleration of the arm about its centre per rad/s of missing speed


def strike(place, v, g, x):
    """height at which the ball arrives at x if it flies freely from now on"""
    if v[0] < .5:
        return -9.
    t = (x - place[0]) / v[0]
    return place[1] + v[1] * t - g * t * t / 2


def gravity(v, level, memory):
    """the plank starts a little above its pillars, so its first fall shows how strong gravity is"""
    now, usual = v[PLANK, 1], -level.gravity[1]
    seen = (memory.get("fall", 0.) - now) / DT
    memory["fall"] = now
    if .85 * usual < seen < 1.15 * usual:
        memory.setdefault("g", seen)
    return memory.get("g", usual)


def act(t, q, v, level, memory, p):
    g = gravity(v, level, memory)
    arm, ball, pillar, motor = level.body(ARM), level.body(BALL), level.body(PILLAR), level.motors[0]
    lift, spin, place, speed = -q[ARM, 2], -v[ARM, 2], q[BALL, :2] - level.body(HUB).start[:2], v[BALL, :2]
    out, push = np.array([-math.cos(lift), math.sin(lift)]), np.array([math.sin(lift), math.cos(lift)])  # along the arm, and the way it pushes
    reach, slide = place @ out, speed @ out
    lever, weight = level.joints[0].at_a[0], g * math.cos(lift)
    inertia = arm.inertia + arm.mass * lever ** 2  # of the arm about the hub

    def swing(wanted, extra):
        """input that gives the arm the wanted spin after one decision, while it makes the ball faster by extra than in free flight"""
        torque = inertia * (wanted - spin) / DT + arm.mass * lever * weight + ball.mass * reach * max(extra, 0) / DT
        return [np.clip((spin + torque / (STIFFNESS * arm.inertia)) / motor.top_speed, .02, 1), 0, 0, 0, 0, 0]

    lost = (spin * slide + weight) * DT  # speed across the arm that the ball loses in one decision of free flight
    if reach < p.start:
        memory["go"] = True
    if "go" not in memory:
        wanted = 4 * (p.tilt - lift)
        return swing(wanted, wanted * reach - speed @ push + lost)

    x = pillar.start[0] - pillar.corners[0][0] - ball.radius - level.body(HUB).start[0]  # the ball touches the pillar here, seen from the hub
    aim = p.height - level.body(HUB).start[1]
    miss = aim - strike(place, speed, g, x)
    if miss < .01 or "gone" in memory:
        memory["gone"] = True
        return [.05, 0, 0, 0, 0, 0]  # a small input holds the arm back. Zero would let it coast into the ball
    gain = (strike(place, speed + .05 * push, g, x) - aim + miss) / .05  # height won per unit of speed across the arm
    if lift < .6 or gain < .01:
        return [1, 0, 0, 0, 0, 0]
    later = reach + (slide + spin * (place @ push)) * DT  # reach after this decision
    return swing((speed @ push + miss / gain - lost) / later, miss / gain)
