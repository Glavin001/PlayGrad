"""Test saved action-space directions through complete original Kinetix episodes."""

import argparse
from inspect import unwrap
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.files import sha, write
from reference.h4_critic import (
    EPS,
    GAMMA,
    NOISE,
    RUN,
    build,
    continuations,
    network,
    weights,
)


def prefix_states(sim, data):
    """Replay the same frozen-policy normal draws from the same generated gaps."""
    states = jax.vmap(sim.reset)(jnp.asarray(data["gaps"]))
    ages = jnp.asarray(data["ages"])

    def tick(carry, inputs):
        s, r, dis, done = carry
        t, noise = inputs
        raw = sim.actor(jax.vmap(sim.obs)(s)) + NOISE * noise
        nxt, reward, _, end = jax.vmap(sim.step)(s, raw)
        live = t < ages

        def select(x, y):
            return jnp.where(live.reshape((-1,) + (1,) * (x.ndim - 1)), x, y)

        return (
            jax.tree.map(select, nxt, s),
            r + live * reward,
            dis + live * reward * GAMMA**t,
            done | (live & end),
        ), None

    zero = jnp.zeros(len(ages), dtype=jnp.float32)
    inputs = (jnp.arange(data["prefix"].shape[1]), jnp.asarray(data["prefix"]).T)
    (states, score, discounted, ended), _ = jax.lax.scan(
        tick, (states, zero, zero, jnp.zeros_like(ages, bool)), inputs
    )
    return states, score, discounted, ended


def prepare_weights(tree):
    """Match XLA's frozen-network constant folding of division by sqrt(var + eps)."""

    def prepare(layers, norm):
        return layers, norm[0], np.float32(1) / np.sqrt(norm[1] + np.float32(EPS))

    return (
        prepare(tree["actor"]["net"], tree["actor"]["obs_norm"]),
        prepare(tree["critic"], tree["cnorm"]),
    )


def forward(params, x):
    """The h4_critic.network MLP with the same precomputed float32 inverse scale."""
    layers, mean, inverse = params
    x = jnp.clip((x - mean) * inverse, -10.0, 10.0)
    for w, b in layers[:-1]:
        x = jax.nn.silu(x @ w + b)
    return (x @ layers[-1][0] + layers[-1][1])[..., 0]


def compile_replay(run, update):
    """Keep original Kinetix static and pass checkpoint leaves as JAX arguments."""
    env = build(run, update)

    def bind(params):
        return env._replace(
            actor=lambda x: forward(params[0], x),
            critic=lambda x: forward(params[1], x),
        )

    @jax.jit
    def prefix(params, gaps, ages, normals):
        data = {"gaps": gaps, "ages": ages, "prefix": normals}
        # The original eager prefix passes its arrays as scan arguments. Its
        # normalization stays dynamic, unlike the jitted continuation below.
        a = params["actor"]
        sim = env._replace(actor=lambda x: network(a["net"], a["obs_norm"], x))
        states, score, discounted, ended = prefix_states(sim, data)
        return states, score, discounted, ended, jax.vmap(sim.obs)(states)

    # The original @jit marks sim (including its captured weights) static.
    # Reuse its implementation under a single JIT with dynamic weights.
    rollout = unwrap(continuations)

    @jax.jit
    def finish(params, states, noise, delta):
        return rollout(bind(params), states, noise, delta)

    return prefix, finish


def differences(x, y):
    diff = x - y
    return {
        "mean": float(diff.mean()),
        "better": int((diff > 1e-6).sum()),
        "equal_within_1e_6": int((abs(diff) <= 1e-6).sum()),
        "worse": int((diff < -1e-6).sum()),
    }


def summarize(result, ages):
    arms = {}
    for name, rows in result.items():
        event = rows["event"]
        arms[name] = {
            "wins": int((event == 1).sum()),
            "hazards": int((event == -1).sum()),
            "timeouts": int((event == 0).sum()),
            "mean_score": float(rows["full_score"].mean()),
            "mean_discounted": float(rows["full_discounted"].mean()),
            "mean_finite_after_prefix": float(rows["finite"].mean()),
            "mean_timeout_bootstrap_after_prefix": float(rows["bootstrap"].mean()),
            "vs_base": differences(rows["full_discounted"], result["base"]["full_discounted"]),
        }
    paired = {}
    for name in ("base", "opposite", "random", "reward", "critic"):
        a, b = result["predicted"], result[name]
        paired[name] = {
            field: differences(a[field], b[field])
            for field in ("full_discounted", "full_score", "finite")
        }
        paired[name].update(
            wins_gained=int(np.sum((a["event"] == 1) & (b["event"] != 1))),
            wins_lost=int(np.sum((a["event"] != 1) & (b["event"] == 1))),
        )
    phases = {}
    for t in sorted(set(ages)):
        phases[str(t)] = {
            name: {
                "wins": int((r["event"][ages == t] == 1).sum()),
                "discounted": float(r["full_discounted"][ages == t].mean()),
            }
            for name, r in result.items()
        }
    return {"n": len(ages), "arms": arms, "predicted_vs": paired, "by_age": phases}


def evaluate(run, source, out, update, replay=None):
    start = monotonic()
    checkpoint = run / f"ckpt/full_{update:06d}.npz"
    with np.load(source, allow_pickle=False) as archive:
        data = dict(archive)
    if sha(checkpoint) != str(data["checkpoint_sha256"]):
        raise ValueError("direction checkpoint mismatch")
    prefix, finish = replay or compile_replay(run, update)
    tree = weights(run, update)
    params = jax.device_put(prepare_weights(tree))
    states, score, discounted, ended, obs = prefix(
        jax.device_put(tree), data["gaps"], data["ages"], data["prefix"]
    )
    if np.any(ended) or not np.array_equal(states.timestep, data["ages"]):
        raise ValueError("terminal event in native prefix")
    score, discounted, obs = jax.device_get((score, discounted, obs))
    result = {}
    for field, offset in data.items():
        if not field.startswith("delta_"):
            continue
        name = field.removeprefix("delta_")
        noise = data["noise"]
        delta = np.zeros_like(noise)
        delta[:, : len(offset)] = offset.T
        row = jax.device_get(finish(params, states, noise, delta))
        if not np.all(row["done"]) or not all(np.isfinite(v).all() for v in row.values()):
            raise ValueError("incomplete or nonfinite native continuation")
        row["full_score"] = score + row["score"]
        row["full_discounted"] = discounted + GAMMA ** data["ages"] * row["finite"]
        result[name] = row
    report = summarize(result, data["ages"])
    report.update(
        update=update,
        checkpoint_sha256=sha(checkpoint),
        directions_sha256=sha(source),
        backend="original_kinetix",
        directions=str(data["method"]),
        max_abs_prestate_error=np.max(np.abs(obs - data["start"]), axis=0).tolist(),
    )
    out.mkdir(parents=True, exist_ok=True)
    rows = out / f"original_{update:06d}.npz"
    np.savez_compressed(
        rows,
        obs=obs,
        prefix_score=score,
        prefix_discounted=discounted,
        **{name + "_" + k: v for name, row in result.items() for k, v in row.items()},
    )
    report["rows_sha256"] = sha(rows)
    write(rows.with_suffix(".json"), report)
    print(
        update,
        report["directions"],
        f"{monotonic() - start:.2f}s",
        {k: (v["wins"], v["mean_discounted"]) for k, v in report["arms"].items()},
        flush=True,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, nargs="+", default=[256])
    args = parser.parse_args()
    replay = compile_replay(args.run, args.updates[0])
    for update in args.updates:
        evaluate(args.run, args.source / f"direction_{update:06d}.npz", args.out, update, replay)
