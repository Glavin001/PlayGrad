"""From how far back does a trained policy win? Original Kinetix, CPU, no training.

python -m reference.demo_points RUN LEVEL [OUT.json [UPDATE,UPDATE,... [NOISE]]]     (environment .venv-kinetix)
Plays the level's hand-written controller once from the normal start and keeps every state. Then a policy takes over at each of these states. Two references show
what the starts are worth by themselves: no input at all, and the policy before training. RUN/dense/*.npz are the saved policies of `demo-starts`, any other arm or PPO (its average action).
With NOISE (default .2, the noise of NablaPO's training) the policies also play 32 noisy games from each point.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType

from reference.original import load_from_json_file
from reference.stability_score import act, load
from solutions.run import Layout, controller

run, level = Path(sys.argv[1]), sys.argv[2]
first = np.load(run / "dense/000000.npz")
ppo, fmt = (run / "ppo.json").exists(), "actor/['obs_norm'][0]" in first
if not fmt:
    from reference.ppo_score import network
    policy, load_ppo = network(level)
    act, load = lambda net, obs: policy(net, obs, None), lambda path, _: load_ppo(path)  # noqa: E731
start, fixed, params = load_from_json_file(level)
env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
key = jax.random.PRNGKey(0)
step = jax.jit(lambda s, a: env.step(key, s, a, params))

layout, code = Layout(level), controller(level)
p, memory, state, states = SimpleNamespace(**code.PARAMS), {}, env.reset(key, params, start)[1], []
while True:
    both = lambda k: np.concatenate([np.asarray(getattr(state.polygon, k)), np.asarray(getattr(state.circle, k))])  # noqa: E731
    q, v = np.c_[both("position"), both("rotation")].astype(float), np.c_[both("velocity"), both("angular_velocity")].astype(float)
    states.append(state)
    u = np.clip(np.asarray(code.act(len(states) - 1, q, v, layout, memory, p), float), [-1] * 4 + [0] * 2, 1) * layout.used
    _, state, _, done, info = step(state, jnp.float32(u))
    if done:
        assert info["GoalR"]
        break
EVERY, NOISY, LONGEST = 4, 32 if len(sys.argv) > 5 else 4, 120  # every fourth state. The controller's whole run is shorter than LONGEST
points = list(range(0, len(states), EVERY))
starts = jax.tree.map(lambda *x: jnp.stack(x), *(states[k] for k in points))


def episode(net, idle, sigma, state, k):
    def body(c, kk):
        obs, s, live = c
        a = jnp.where(idle, 0., act(net, obs)) + sigma * jax.random.normal(kk, (6,))
        o, t, r, done, info = env.step(key, s, a, params)
        pick = lambda x, y: jnp.where(live, x, y)  # noqa: E731
        return (pick(o, obs), jax.tree.map(pick, t, s), live & ~done), (live & done) * jnp.where(info["GoalR"], 1, jnp.where(r < -.5, -1, 0))
    return jax.lax.scan(body, (env.get_obs(state), state, True), jax.random.split(k, LONGEST))[1].sum()


NOISE = float(sys.argv[5]) if len(sys.argv) > 5 else .2
sigma = jnp.array([0.] + [NOISE] * NOISY)
many = jax.jit(jax.vmap(jax.vmap(episode, (None, None, 0, None, 0)), (None, None, None, 0, None)))
updates = ([0, 2, 8, 28, 76, 152] if ppo else [0, 60, 240, 960, 2440, 4860]) if len(sys.argv) < 5 else list(map(int, sys.argv[4].split(",")))
rows = []
print(f"{len(states)} decisions. One character per start, first to last: # goal, x hazard, . neither", flush=True)
for name, u, idle in [("no input", 0, True), *((f"update {u}", u, False) for u in updates)]:
    end = np.asarray(many(load(run / f"dense/{u:06d}.npz", "actor"), idle, sigma, starts, jax.random.split(key, NOISY + 1)))
    rows.append(dict(policy=name, points=points, end=end[:, 0].tolist(), noisy_goals=(end[:, 1:] == 1).mean(1).tolist(), noisy_hazards=(end[:, 1:] == -1).mean(1).tolist()))
    print(f"{name:12}", "".join({1: "#", -1: "x"}.get(int(x), ".") for x in end[:, 0]),
          " ".join(f"{100 * x:.0f}" for x in (end[:, 1:] == 1).mean(1)) if NOISY > 4 else "", f"noisy: goal {(end[:, 1:] == 1).mean():.2f}, hazard {(end[:, 1:] == -1).mean():.2f}", flush=True)
if len(sys.argv) > 3:
    Path(sys.argv[3]).write_text(json.dumps(dict(level=level, noise=NOISE, decisions=len(states), rows=rows)))
