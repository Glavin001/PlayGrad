"""Record every winning hand-written controller in original Kinetix, for docs/replay/levels. CPU only, no training.

python -m reference.record_solutions OUT.json [LEVEL=RUN:UPDATE ...]          (environment .venv-kinetix, like reference.demo_points)
OUT.json gets one level per line. With LEVEL=RUN:UPDATE a saved NablaPO policy plays that level too, without noise. Poses are in thousandths of a unit after every
decision (1/30 s). "far" is the distance to the goal that the reward pays for. Balancing controllers are left out, because they do not win.
"""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType

from reference.original import load_from_json_file
from reference.stability_score import act, load
from solutions.run import LIMIT, Layout, controller

steps, key = {}, jax.random.PRNGKey(0)


def game(name):
    level, fixed, params = load_from_json_file(name)
    if name[0] not in steps:
        env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
        steps[name[0]] = env, jax.jit(lambda s, a: env.step(key, s, a, params)), jax.jit(act)
    env, step, net = steps[name[0]]
    return env.reset(key, params, level), step, net


def look(state):
    both = lambda k: np.concatenate([np.asarray(getattr(state.polygon, k)), np.asarray(getattr(state.circle, k))])  # noqa: E731
    return np.c_[both("position"), both("rotation")].astype(float), np.c_[both("velocity"), both("angular_velocity")].astype(float)


def play(name, policy=None):
    layout, code = Layout(name), controller(name)
    (obs, state), step, net = game(name)
    p, memory = SimpleNamespace(**code.PARAMS), {}
    moving = [b.id for b in layout.bodies if b.moves]
    joints = np.asarray(state.joint.active)
    frames, far, end = [], [], "time"
    for t in range(LIMIT + 1):
        q, v = look(state)
        if t:
            far.append(float(state.last_distance))
        frames.append(np.r_[q[moving].ravel(), np.asarray(state.joint.global_position)[joints].ravel()])
        if t and done:
            end = "goal" if info["GoalR"] else "hazard" if reward < -.5 else "time"
            break
        u = net(policy, obs) if policy else code.act(t, q.copy(), v.copy(), layout, memory, p)
        u = np.clip(np.asarray(u, float), [-1] * 4 + [0] * 2, 1) * layout.used
        frames[-1] = np.r_[frames[-1], [u[x.input] for x in layout.thrusters]]
        obs, state, reward, done, info = step(state, jnp.float32(u))
    frames[-1] = np.r_[frames[-1], np.zeros(len(layout.thrusters))]
    far = [far[0], *far[:-1], far[-2]]  # Kinetix clears the distance on the last decision, and has none before the first
    k = lambda x: np.round(1000 * np.asarray(x)).astype(int).tolist()  # noqa: E731
    return dict(end=end, steps=len(frames) - 1, f=[k(x) for x in frames], far=k(far)), layout, moving


def main(out, *policies):
    policies = dict(x.split("=", 1) for x in policies)
    names = subprocess.run(["git", "ls-files", "solutions/[sml]_*.py"], capture_output=True, text=True, check=True).stdout.split()
    lines, paper = [], json.loads(Path("docs/paper-ppo.json").read_text())["levels"]
    for f in names:
        name = Path(f).stem.replace("_", "/", 1)
        if getattr(controller(name), "BALANCE", False):
            continue
        script, layout, moving = play(name)
        assert script["end"] == "goal", (name, script["end"])
        near = lambda x: np.round(x, 4).tolist()  # noqa: E731
        rates = [x for x in paper.get(name, {}).get("solve_rate", []) if x is not None]
        row = dict(level=name, how=" ".join(controller(name).__doc__.split()), paper=max(rates, default=None), moving=moving, bodies=[dict(id=b.id, kind=b.kind, p=near(b.start), **(dict(r=round(b.radius, 4)) if b.circle else dict(v=near(b.corners)))) for b in layout.bodies],
                   thrusters=[dict(body=t.body, at=near(t.at), angle=round(t.angle, 4)) for t in layout.thrusters], script=script)
        if name in policies:
            run, update = policies[name].rsplit(":", 1)
            row["trained"] = play(name, load(Path(run) / f"dense/{int(update):06d}.npz", "actor"))[0]
        print(name, script["steps"], row.get("trained", {}).get("end", ""), flush=True)
        lines.append(json.dumps(row, separators=(",", ":")))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text("[\n" + ",\n".join(lines) + "\n]\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
