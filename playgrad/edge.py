"""Original planar pusher demo. The CPU and CUDA paths share Level and its six bindings."""
from copy import deepcopy
import math

import numpy as np

from playgrad.levels import Level

TASK = "demo/ball_edge"
DT = 1./60
LEDGE = 3.3
TOP = 1.8
RADIUS = .18
HORIZON = 90
PULSE = 10
PROBE = 24
BRANCHES = {"still": 0., "weak": .22, "strong": .82, "reverse": -.62}
FRICTIONS = {"low": .10, "high": .38}
STARTS = ("stationary", "rolling", "blocked")


def box(x, y, width, height, moving=False):
    w, h = width/2, height/2
    mass = width*height*2
    return dict(position=[x, y], velocity=[0., 0.], rotation=0., angular_velocity=0.,
                inverse_mass=1/mass if moving else 0.,
                inverse_inertia=12/(mass*(width**2+height**2)) if moving else 0.,
                active=True, collision_mode=1, restitution=0., role=int(moving),
                n_vertices=4, vertices=[[w, h], [w, -h], [-w, -h], [-w, h]])


def scene(start="stationary", friction="low"):
    if start not in STARTS or friction not in FRICTIONS:
        raise ValueError("unknown starting condition or surface")
    floor = box(LEDGE/2, TOP/2, LEDGE, TOP)
    stop = box(2.83, TOP+.34, .13, .68)
    stop["active"] = start == "blocked"
    stop["role"] = 3
    pusher = box(1.43, TOP+RADIUS, .72, 2*RADIUS, True)
    speed = 1.55 if start == "rolling" else 0.
    mass = math.pi*RADIUS**2
    ball = dict(position=[2.05, TOP+RADIUS], velocity=[speed, 0.], radius=RADIUS,
                rotation=0., angular_velocity=-speed/RADIUS, active=True, collision_mode=1,
                inverse_mass=1/mass, inverse_inertia=2/(mass*RADIUS**2), restitution=0., role=2)
    # Roles provide colors in the shared renderer. The custom task evaluates the edge crossing.
    for i, body in enumerate([floor, stop, pusher, ball]):
        body.update(id=i, friction=FRICTIONS[friction])
    thrusters = [dict(active=True, object_index=2, relative_position=[0., 0.],
                      thruster_binding=i, rotation=math.pi*i, power=1.) for i in range(2)]
    return dict(env_params=dict(dt=DT, base_thruster_power=16., base_friction=1./math.sqrt(2),
                                clip_position=15., clip_velocity=100., clip_angular_velocity=100.,
                                dense_reward_scale=0., max_timesteps=HORIZON),
                static_env_params=dict(num_polygons=3, num_circles=1, num_joints=0, num_thrusters=2,
                                       num_motor_bindings=4, num_thruster_bindings=2, frame_skip=1,
                                       num_solver_iterations=20, screen_dim=[500, 500]),
                env_state=dict(polygon=[floor, stop, pusher], circle=[ball], joint=[],
                               thruster=thrusters, gravity=[0., -9.81]))


def action(push, xp=np):
    z = push*0.
    return xp.stack((z, z, z, z, xp.maximum(push, 0.), xp.maximum(-push, 0.)), axis=-1)


class Edge(Level):
    def __init__(self, start="stationary", friction="low"):
        super().__init__(TASK, scene=scene(start, friction))
        self.start, self.friction = start, friction

    def reset(self):
        state = super().reset()
        state.update(distance=LEDGE-state["q"][3], crossed_at=None, dropped_at=None)
        return state

    def step(self, state, push):
        if not (np.isfinite(push) and abs(push) <= 1.):
            raise ValueError("push must be in [-1, 1]")
        # Ignore color-pair events. Crossing the edge is the only native event.
        nxt = super().step(state, action(push))
        gap = LEDGE-nxt["q"][3]
        first = gap <= 0 and state["crossed_at"] is None
        crossing = nxt["step"] if first else state["crossed_at"]
        drop = state["dropped_at"]
        if drop is None and crossing is not None and nxt["q"][4]+RADIUS < TOP:
            drop = nxt["step"]
        nxt.update(distance=gap, crossed_at=crossing, dropped_at=drop, event=int(first),
                   score=float(crossing is not None), reward=float(first),
                   terminated=False, truncated=nxt["step"] >= HORIZON)
        return nxt


def rollout(level, snapshot, push, steps=HORIZON):
    """Advance a copy with a finite pulse, followed by zero action."""
    state = deepcopy(snapshot)
    frames = [list(state["q"])]
    modes = []
    for tick in range(steps):
        state = level.step(state, push if tick < PULSE else 0.)
        frames.append(state["q"])
        modes.append(sorted(tuple(sorted(pair)) for pair in state["contacts"]))
        if state["truncated"]:
            break
    return dict(frames=frames, contacts=modes, crossed_at=state["crossed_at"], dropped_at=state["dropped_at"],
                outcome=int(state["score"]), final_gap=state["distance"])


SCALES = (.01, .003, .001)
SUPPORT = (-.95, -.70, -.45, -.15, .05, .15, .3, .5, .7, .95)


def sensitivity(level, parent, strength, base):
    """Centered estimates of the signed gap at 0.4 s. Never differentiate the binary outcome."""
    samples = []
    for h in SCALES:
        lo, hi = [rollout(level, parent, strength+dx, PROBE) for dx in (-h, h)]
        slope = (lo["frames"][-1][3]-hi["frames"][-1][3])/(2*h)
        same_contacts = lo["contacts"] == hi["contacts"] == base["contacts"][:PROBE]
        before = all(r["crossed_at"] is None or r["crossed_at"] > PROBE for r in (base, lo, hi))
        samples.append(dict(h=h, slope=slope, same_contacts=same_contacts, before_edge=before))
    for a, b in zip(samples, samples[1:]):
        if (a["same_contacts"] and b["same_contacts"] and a["before_edge"] and b["before_edge"]
                and abs(a["slope"]-b["slope"]) <= .001+.05*abs(a["slope"])):
            return dict(slope=a["slope"], stable=True, h=a["h"], samples=samples)
    return dict(slope=samples[-1]["slope"], stable=False, h=SCALES[-1], samples=samples)


def forecast(level, parent):
    """Fit a piecewise-linear response curve on separate strengths for this snapshot."""
    bank = np.asarray([rollout(level, parent, a)["frames"] for a in SUPPORT])[:, :, 3:5]

    def predict(a):
        idx = int(np.searchsorted(SUPPORT, a))
        alpha = (a-SUPPORT[idx-1])/(SUPPORT[idx]-SUPPORT[idx-1])
        return bank[idx-1]*(1-alpha)+bank[idx]*alpha

    return predict


def experiment(start, friction):
    import hashlib
    import json

    level = Edge(start, friction)
    parent = level.reset()
    digest = lambda: hashlib.sha256(json.dumps(parent, sort_keys=True).encode()).hexdigest()
    initial = digest()
    predict = forecast(level, parent)
    results, playback = {}, {}
    trajectories = {name: rollout(level, parent, a) for name, a in BRANCHES.items()}
    for name in reversed(BRANCHES):
        a = BRANCHES[name]
        run = trajectories[name]
        duplicate = rollout(level, json.loads(json.dumps(parent)), a)
        if duplicate != run or initial != digest():
            raise AssertionError("snapshot mutation or branch replay mismatch")
        expected = start == "rolling" or (name == "strong" and start != "blocked")
        if run["outcome"] != expected or (run["dropped_at"] is not None) != expected:
            raise AssertionError(f"unexpected native result for {start}/{friction}/{name}")
        predicted = predict(a)
        crossing = np.flatnonzero(predicted[:, 0] >= LEDGE)
        actual = np.asarray(run["frames"])
        results[name] = dict(push=a, outcome=run["outcome"], crossing=run["crossed_at"],
                             discontinuity_at=run["crossed_at"], drop=run["dropped_at"],
                             final_gap=run["final_gap"], probe_gap=LEDGE-float(actual[PROBE, 3]),
                             derivative=sensitivity(level, parent, a, run),
                             predicted_crossing=int(crossing[0]) if len(crossing) else None,
                             position_mae=float(np.linalg.norm(predicted-actual[:, 3:5], axis=1).mean()))
        playback[name] = dict(actual=actual.round(5).tolist(), predicted=predicted.round(5).tolist())
    return dict(start=start, friction=FRICTIONS[friction], snapshot_sha256=initial,
                model_sha256=hashlib.sha256(level.xml.encode()).hexdigest(), snapshot=parent,
                replay_exact=True, branches=results), playback
