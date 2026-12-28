"""A gripper on a two-link arm, which hangs from a post. The green box starts loose between the open fingers and must reach the goal on the other side.
So the fingers close on it at once, the arm folds, passes under the post well above the hazard on the floor, stretches out again and drops the box on the goal.
If the box is not in the hand, the arm moves the open hand to it first, so the same `act` also wins l/grasp_hard."""
import math

import numpy as np

PARAMS = dict(gain=8.,      # wanted turning speed of a joint per rad of wrong angle, in 1/s
              ahead=.35,    # the arm heads for a point this far (rad, and units of reach) from where the hand is now, so it moves at an even speed
              palm=.28,     # from the wrist to the middle of the hand
              catch=.45,    # the fingers close when the box is this close to the middle of the hand. They need time, so this is more than the box's size
              dash=4.,      # speed of the hand, to work out where it can meet a falling box
              squeeze=10,   # decisions that the fingers need to close
              fold=1.45,    # reach from the post to the hand while the arm swings past the floor
              stretch=.35,  # the arm stretches out when the direction to the target is less than this wrong, in rad
              hover=.5,     # height above the goal from which the box is dropped, so that the fingers have room to open
              aim=.6)       # let go when the box will land within this share of the goal's half width
WINS = .8  # openings 5 and 6 throw the box at the wall, and catching it there is luck. 15 of 16 in both games, 13 or 14 with slightly different settings
FOREARM, UPPER, FINGER = 4, 5, 6


def half(body):
    """half of the body's width and height"""
    return (body.radius, body.radius) if body.circle else body.corners[0]


def act(t, q, v, level, memory, p):
    green, goal = level.of("green")[0], level.of("goal")[0]
    wrist, elbow, post = [next(j for j in level.joints if (j.a, j.b) == k) for k in ((FOREARM, FINGER), (FOREARM, UPPER), (UPPER, 12))]
    a = post.at_a[1] - elbow.at_b[1]           # from the post to the elbow
    b = wrist.at_a[1] - elbow.at_a[1] + p.palm  # from the elbow to the middle of the hand
    # all points as seen from the post, all directions measured from hanging down, positive to the right
    base = q[post.b, :2]
    box, (vx, vy), target = q[green.id, :2] - base, v[green.id, :2], q[goal.id, :2] - base
    upper, fore = q[UPPER, 2], q[FOREARM, 2] - math.pi
    hand = np.array([a * math.sin(upper) + b * math.sin(fore), -a * math.cos(upper) - b * math.cos(fore)])
    gap = math.hypot(*(box - hand))
    memory["held"] = memory.get("held", 0) + 1 if gap < p.catch else 0
    grip = 1 if memory["held"] else -1
    if memory["held"] > p.squeeze:
        # carry it to the goal, and let go where it falls onto the goal. The fingers need about a tenth of a second to open
        rest = target[1] + half(goal)[1] + half(green)[1]
        off, fall = box[0] - target[0], .1 + math.sqrt(2 * max(box[1] - rest, 0) / -level.gravity[1])
        if box[1] < rest + p.hover + .2 and max(abs(off), abs(off + vx * fall)) < p.aim * half(goal)[0]:
            memory["done"] = True
        tx, ty = np.array([target[0], rest + p.hover]) + hand - box  # the box itself, wherever it lies in the hand, must be above the goal
    else:
        # go to where the box will be when the hand gets there. The walls stop it, and it falls freely unless it lies on something
        wait = gap / p.dash
        tx = np.clip(box[0] + vx * wait, half(green)[0] - base[0], 5 - half(green)[0] - base[0])
        ty = box[1] + vy * wait + (level.gravity[1] * wait ** 2 / 2 if vy < -.3 else 0)
    way, now, far, reach = math.atan2(tx, -ty), math.atan2(hand[0], -hand[1]), math.hypot(tx, ty), math.hypot(*hand)
    if abs(way - now) > p.stretch:
        far = min(far, p.fold)
    swing = 1 if abs(far - reach) < .5 or abs(way - now) < p.stretch else .2  # fold first, then swing
    r = np.clip(reach + np.clip(far - reach, -p.ahead, p.ahead), abs(a - b) + .05, a + b - .02)
    way = now + np.clip(way - now, -p.ahead, p.ahead) * swing
    # the triangle of post, elbow and hand. The elbow stays on the right of the line from the post to the hand
    lean = math.acos(np.clip((a * a + r * r - b * b) / (2 * a * r), -1, 1))
    bend = math.acos(np.clip((a * a + b * b - r * r) / (2 * a * b), -1, 1)) - math.pi
    turn_upper, turn_elbow = p.gain * (way + lean - upper), p.gain * (bend - (fore - upper))
    # the motors hold a speed by themselves. +1 of input 1 turns the upper arm clockwise and +1 of input 2 folds the elbow
    top = {m.input: m.top_speed for m in level.motors}
    if "done" in memory:
        grip = -1
    return [grip, np.clip(-turn_upper / top[1], -1, 1), np.clip(-turn_elbow / top[2], -1, 1), -grip, 0, 0]
