"""Three links on the floor, two motors, a goal 3.5 units to the right and 8.5 seconds. Crawling is too slow, so it hops, about 0.2 units and 0.4 s per hop.
The joints are bent like a wave that starts anew at each landing. As the chain lands, the tail link swings up and the head link levels out. That stamps the front of the
middle link on the floor, and its friction throws the chain up and forward. In the air the tail swings back down and the head folds down, ready for the next landing.
A plain clock works only while its beat happens to fit the hops. So the wave waits in the folded pose until the chain comes down, and restarts early if it lands early."""
import math

import numpy as np

PARAMS = dict(tail=.84, tail_swing=.42,    # middle and width of the swing of the bend between tail and middle link, radians
              head=-.35, head_swing=1.2,   # the same between middle and head link. It is wider than the joint allows, so the head goes quickly from stop to stop
              rate=.63,                    # radians of the wave per decision, so a full wave takes 10 decisions
              start=-1.3, ahead=.97,       # phase of the tail at landing, and how far the head is ahead of it
              gain=34.,                    # wanted joint speed per radian of error
              lead=.05,                    # seconds before touchdown at which the stroke starts, the time that a motor needs
              fall=.25, wait=8,            # a landing is a fall at this speed. After this many decisions of waiting on the floor, go without one
              early=5.4,                   # phase after which a landing restarts the wave
              harder=.23, usual=.55,       # swing the tail higher after a landing that is faster than usual
              level=1.7, nose=.11)         # swing it higher too when the head is lower than this much above the tail, which turns the nose up again
WINS = .7  # The hops are chaotic: a tiny change of the start or of a number gives other hops. On openings that nothing was tuned on, PlayGrad's version wins 25 of 34
#            and the original 15 of 17. The rest run out of time. The numbers above come from an automated search over the parameters, not from reasoning.
CHAIN = TAIL, MIDDLE, HEAD = 4, 5, 6
FLOOR = .4


def act(t, q, v, level, memory, p):
    height = min(q[b, 1] + x * math.sin(q[b, 2]) + y * math.cos(q[b, 2]) for b in CHAIN for x, y in level.body(b).corners) - FLOOR
    sink = -v[list(CHAIN), 1].mean()
    phase = memory.get("phase", 0) + p.rate
    waited = memory.get("waited", 0) + 1 if phase >= 2 * math.pi else 0
    landing = sink > p.fall and height < .01 + p.lead * sink or waited > p.wait and height < .03
    if landing and phase > p.early:
        phase, waited, memory["impact"] = 0, 0, np.clip(sink - p.usual, -.6, .6)
    memory["phase"], memory["waited"] = min(phase, 2 * math.pi), waited

    wave = memory["phase"] + p.start
    nose_down = np.clip(q[TAIL, 1] - q[HEAD, 1] + p.nose, -.25, .25)
    wanted = np.array([p.tail + p.tail_swing * math.sin(wave) + p.harder * memory.get("impact", 0) + p.level * nose_down,
                       p.head + p.head_swing * math.sin(wave + p.ahead)])
    bend = np.array([q[MIDDLE, 2] - q[TAIL, 2], q[HEAD, 2] - q[MIDDLE, 2]])
    return [*np.clip(p.gain * (wanted - bend) / level.motors[0].top_speed, -1, 1), 0, 0, 0, 0]
