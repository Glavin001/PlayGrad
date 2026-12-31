"""The goal stands on a lower platform across a gap that is too wide to drive over.

The car runs to the edge and slams its pole down behind itself. The pole pushes it off the edge and into a
forward somersault. In the air the pole swings over to the front, which stops the somersault and brings the weight
forward. The car lands with its nose or its tail on the far platform, hops up, and lowers the pole onto the goal.
"""
import numpy as np

PARAMS = dict(
    start=.84,   # the car first backs up to here and stands still, so every run starts the same way
    speed=1.45,  # running speed; the wheels reach 1.75 at most, so there is room to correct it
    speedup=2.6, # acceleration of the run, less than the wheels can give
    slip=.6,     # the wheels never turn this much faster than the car moves, or strong motors lose their grip
    slam=1.4,    # car centre where the pole starts to slam; the run is timed so that a decision falls on this spot
    cock=.45,    # the pole leans back by this angle during the run
    hub=1.88,    # the front wheel is held here, just past the corner at 1.795: further back the push goes up instead of forward
    grip=10,     # wheel command per metre of error in that position
    turn=2.1,    # nose-down angle where the push ends; the motor runs out of speed soon after
    front=1.5,   # the pole points this far to the right of vertical in flight and before a hop
    kp=.8, kd=.08,  # torque per radian and per rad/s that holds the pole there
    lift=.6,     # torque limit while standing or hanging, more would tip the car over backwards
    calm=3.,     # the hop starts when the pole turns slower than this
    top=.1,      # the hop swings the pole back to about vertical
    rest=.8,     # and then catches it at this angle to the left
    soft=1.3,    # torque limit of the catch, which pulls the car back
    stop=3.3,    # the car stops here, just before it would push the goal away
    ahead=1.4)   # the pole comes down to this angle to the right and touches the goal
# The far platform is only just within reach and the car often lands hanging on its edge, so a few hundredths in the
# jump decide. All random openings win. The losses are cases with other motor power or gravity, which change the jump.
# They are not shown to be impossible: one launch setting does not suit them all.
# The somersault was found with a random search over an earlier version's parameters. These values come from traces and small hand sweeps.
WINS = .7
CAR, POLE, FRONT, REAR = 6, 7, 12, 13


def act(t, q, v, level, memory, p):
    x, y, pitch = q[CAR]
    lean, rate = q[POLE, 2] - pitch, v[POLE, 2] - v[CAR, 2]
    up = (q[POLE, 2] + np.pi) % (2 * np.pi) - np.pi  # pole against the vertical, negative leans right
    tail, lead = sorted((q[FRONT], q[REAR]), key=lambda w: w[0])  # the car may land upside down
    now = memory.get("now", "back")

    def twist(torque, limit=2.2):  # motor torque is 2.26 * tanh((asked - actual speed) / 10): ask for the speed that gives this one
        return (rate + 10 * np.arctanh(np.clip(torque, -limit, limit) / 2.26)) / 13.2

    weight = -.185 * np.sin(up)  # torque that carries the pole
    drive, pole = -1, p.cock - lean
    if now == "back":
        drive = np.clip(4 * (x - p.start), -.35, .35)  # slowly, or the rear wheel rolls off the left end
        if abs(x - p.start) < .006 and np.abs(v[[CAR, POLE]]).max() < .1:
            now = "run"
    if now == "run":  # follow one motion, so that place, speed and decision agree at the slam in every case
        ran = (t - memory.setdefault("went", t)) / 30
        gain = min(ran, p.speed / p.speedup)
        behind = p.start + p.speedup * gain * (ran - gain / 2) - x
        want = p.speedup * gain + 10 * behind
        drive = -min(want + 1.5 * (want - v[CAR, 0]), v[CAR, 0] + p.slip) / 1.75
        if x > p.slam - .5 * p.speed / 30:
            now = "slam"
    if now == "slam":
        drive, pole = p.grip * (q[FRONT, 0] - p.hub), 1
        if pitch < -p.turn:
            now = "swing"
    if now == "swing":
        pole = -1
        if up < 0:
            now = "fly"
    if now in ("fly", "lift"):
        pole = twist(-p.kp * (up + p.front) - p.kd * rate + weight, 2.2 if now == "fly" else p.lift)
        hangs = lead[0] > 2.85 and tail[0] < 2.76 and y < 2.5 and abs(v[CAR, 1]) < .6
        if hangs and abs(up + p.front) < .35 and abs(rate) < p.calm:
            now = "hop"
    if now == "hop":
        pole = 1
        if up > p.top:
            now = "catch"
    if now == "catch":
        pole = twist(1.5 * (p.rest - up) - .1 * rate, p.soft)
        if abs(rate) < 1:
            now = "lift"
    if now in ("fly", "lift", "hop", "catch") and tail[0] > 2.8 and tail[1] > 2.4:
        now = "across"
    if now == "across":
        drive = 6 * (x - p.stop) + 1.5 * v[CAR, 0]
        pole = twist(-.6 * (up + p.ahead) - .08 * v[POLE, 2] + weight, p.lift)
    memory["now"] = now
    return [np.clip(drive, -1, 1), np.clip(pole, -1, 1), 0, 0, 0, 0]
