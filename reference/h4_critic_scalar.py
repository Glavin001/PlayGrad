"""Separate scalar Kinetix replay of recorded H4 controller and forced-action paths."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file

from playgrad.files import read, sha, write
from playgrad.inference import load


def replay(run, out):
    meta = read(out / "native.json")
    cfg = read(run / "config.json")["values"]
    step = meta["update"]
    mean = load(run, step, raw=True)
    with np.load(out / "continuations.npz", allow_pickle=False) as raw:
        archive = {k: raw[k] for k in raw.files}
    with np.load(run / f"ckpt/full_{step:06d}.npz", allow_pickle=False) as f:
        center, var = (f[f"cnorm/[{i}]"] for i in range(2))
        net = [tuple(f[f"critic/[{i}][{j}]"] for j in (0, 1)) for i in range(3)]
    gamma = cfg["learner.gamma"]
    sigma = cfg["learner.window.act_noise"]
    init, fixed, params = load_from_json_file(meta["level"])
    env = make_kinetix_env(
        ActionType.CONTINUOUS,
        ObservationType.SYMBOLIC_FLAT,
        None,
        params,
        fixed,
        auto_reset=False,
    )

    def features(s):
        return np.r_[
            np.asarray(s.polygon.position)[4] - np.asarray(s.circle.position)[1],
            np.asarray(s.polygon.velocity)[4] - np.asarray(s.circle.velocity)[1],
        ]

    def value(s):
        obs = features(s).astype(float)
        h = np.clip(
            (obs - center)
            / np.sqrt(var.astype(float) + cfg["learner.critic.norm_eps"]),
            -10.0,
            10.0,
        )
        for i, (w, b) in enumerate(net):
            h = h @ w + b
            if i < 2:
                h = h / (1 + np.exp(-h))
        return float(h[0])

    def shocks(seed, n):
        keys = jax.random.split(jax.random.PRNGKey(seed), params.max_timesteps)
        return np.asarray(
            jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(k, 7), (n,)))(keys)
        )

    count = len(meta["gaps"])
    prefix = shocks(meta["prefix_seed"], count)
    noise = shocks(meta["noise_seed"], count * len(meta["ages"]) * meta["repeats"])
    traces = []
    for gap_index in (0, 4):
        for age in (0, 8):
            (i,) = np.flatnonzero(
                (archive["age"] == age) & (archive["index"] == gap_index)
            )
            column = (meta["ages"].index(age) * count + gap_index) * meta["repeats"]
            for forced in (None, 0, 0.5, 1):
                position = init.circle.position.at[1, 0].set(
                    init.polygon.position[4, 0] - meta["gaps"][gap_index]
                )
                state = init.replace(circle=init.circle.replace(position=position))
                controls = []
                finite = 0.0
                for t in range(params.max_timesteps):
                    z = prefix[t, gap_index] if t < age else noise[t - age, column]
                    action = np.zeros(6, np.float32)
                    action[4] = np.clip(
                        (mean(features(state))[0] + sigma * z + 1) / 2, 0.0, 1.0
                    )
                    if t == age and forced is not None:
                        action[4] = forced
                    controls.append(float(action[4]))
                    previous_distance = state.last_distance
                    _, state, reward, done, info = env.step(
                        jax.random.PRNGKey(0), state, jnp.asarray(action), params
                    )
                    if t >= age:
                        finite += float(reward) * gamma ** (t - age)
                    # Recover the hard event independently of the vector worker,
                    # including a possible hazard on the timeout decision.
                    event = 0
                    if done:
                        dense = (
                            0.0
                            if float(previous_distance) == -1
                            else (float(previous_distance) - float(info["distance"]))
                            * params.dense_reward_scale
                        )
                        hard = float(reward) - dense
                        event = round(hard)
                        if abs(hard - event) > 1e-5 or event not in (-1, 0, 1):
                            raise ValueError("invalid native end reward")
                    terminal = event != 0
                    if t == age:
                        one = float(reward) + (0 if terminal else gamma * value(state))
                    if done:
                        break
                steps = t + 1 - age
                total = finite + (0 if terminal else gamma**steps * value(state))
                mode = "mc" if forced is None else "action"
                idx = (i, 0) if forced is None else (i, meta["thrust"].index(forced), 0)
                gap = {
                    k: abs(v - float(archive[mode + "_" + k][idx]))
                    for k, v in (
                        ("finite", finite),
                        ("bootstrap", total),
                        ("one_step", one),
                    )
                }
                if (
                    steps != archive[mode + "_steps"][idx]
                    or event != archive[mode + "_event"][idx]
                ):
                    raise ValueError("scalar and vector outcomes differ")
                traces.append(
                    {
                        "index": gap_index,
                        "age": age,
                        "first": forced,
                        "steps": steps,
                        "success": bool(info["GoalR"]),
                        "event": event,
                        "finite": finite,
                        "one_step": one,
                        "errors": gap,
                        "controls": controls,
                    }
                )
    max_errors = {k: max(x["errors"][k] for x in traces) for k in traces[0]["errors"]}
    result = {
        "count": len(traces),
        "max_errors": max_errors,
        "traces": traces,
        "source": sha(__file__),
        "actor": sha(run / f"ckpt/actor_{step:06d}.npz"),
        "native": sha(out / "continuations.npz"),
    }
    write(out / "scalar.json", result)
    print("scalar check", len(traces), max_errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    replay(args.run, args.out)
