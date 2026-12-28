"""Unfiltered paired and independent full episodes using cheap non-learning controls."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from playgrad.files import read, sha, write
from playgrad.procedural.partition import digest, seed_for

ROOT = Path("runs/procedural-sweep")
OUT = Path("reports/procedural-sweep")
CONTROLS = ("idle", "held", "alternating")
HORIZON = 256


def policies(size, index):
    # Common random controls by index, independent of reset state or solver.
    rng = np.random.default_rng(seed_for(size, "heldout", index, "control"))
    sampled = rng.uniform([-1.] * 4 + [0.] * 2, 1., (2, 6))
    actions = np.zeros((len(CONTROLS), HORIZON, 6), np.float32)
    actions[1] = sampled[0]
    actions[2] = sampled[(np.arange(HORIZON) // 16) % 2]
    return actions


def native(size, count):
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.environment.ued import ued
    from playgrad.procedural.coverage import raw
    from playgrad.procedural.worker import pack

    p, f = ued.EnvParams(), ued.static_env_params_from_size(size)
    assert p.max_timesteps == HORIZON
    reset = ued.make_reset_fn_sample_kinetix_level(p, f, ued.UEDParams())
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                           None, p, f, auto_reset=False)
    score = env.compute_reward_info

    def observed(state, manifolds):
        event, info = score(state, manifolds)
        return event, dict(info, hard_event=event)

    env.compute_reward_info = observed

    def episode(state, actions):
        def advance(carry, command):
            state, done = carry
            _, nxt, reward, ended, info = env.step(jax.random.PRNGKey(0), state, command, p)
            # All post-terminal samples are masked out of every statistic.
            nxt = jax.tree.map(lambda a, b: jnp.where(done, a, b), state, nxt)
            return (nxt, done | ended), (
                jnp.where(done, 0., reward), jnp.where(done, 0, info["hard_event"]), ended & ~done)
        return jax.lax.scan(advance, (state, jnp.array(False)), actions)[1]

    run = jax.jit(jax.vmap(jax.vmap(episode, (None, 0))))
    for split in ("heldout", "oracle"):
        batches, hashes = [], []
        for start in range(0, count, 16):
            ids = range(start, min(start + 16, count))
            states = [reset(jax.random.PRNGKey(seed_for(size, split, i))) for i in ids]
            hashes.extend(raw(pack(s, p, f)) for s in states)
            states = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
            batches.append(jax.device_get(run(states, np.stack([policies(size, i) for i in ids]))))
        rewards, events, done = [np.concatenate(v) for v in zip(*batches, strict=True)]
        if not np.isfinite(rewards).all() or not (done.sum(-1) == 1).all():
            raise RuntimeError("Invalid native trajectory")
        steps = done.argmax(-1) + 1
        event = events.sum(-1).astype(np.int8)
        if ((event == 0) & (steps != HORIZON)).any():
            raise RuntimeError("Unexpected early native truncation")
        np.savez_compressed(ROOT / f"{size}-{split}.npz", rewards=rewards, events=event, steps=steps,
                            hashes=hashes)
        print(size, split, "original successes", (event == 1).sum(0))


def port(size, count):
    from playgrad.levels import Level
    from playgrad.procedural.coverage import raw

    shape = (count, len(CONTROLS))
    rewards = np.zeros((*shape, HORIZON))
    events = np.zeros(shape, np.int8)
    steps = np.zeros(shape, int)
    hashes = []
    with (ROOT / f"{size}-heldout.jsonl").open() as f:
        for i, row in enumerate(map(json.loads, f)):
            if i >= count:
                break
            if row["seed"] != seed_for(size, "heldout", i):
                raise RuntimeError("Missing or reordered held-out case")
            level = Level(f"heldout-{row['seed']}", scene=row["scene"])
            hashes.append(raw(row["scene"]))
            for j, commands in enumerate(policies(size, i)):
                s = level.reset()
                for t, a in enumerate(commands):
                    s = level.step(s, a)
                    rewards[i, j, t] = s["reward"]
                    if s["terminated"] or s["truncated"]:
                        events[i, j], steps[i, j] = s["event"], s["step"]
                        break
    if not (steps > 0).all() or not np.isfinite(rewards).all():
        raise RuntimeError("Invalid port trajectory")
    np.savez_compressed(ROOT / f"{size}-port.npz", rewards=rewards, events=events, steps=steps,
                        hashes=hashes)
    print(size, "port successes", (events == 1).sum(0))


def summarize(size):
    files = {}
    for split in ("port", "heldout", "oracle"):
        with np.load(ROOT / f"{size}-{split}.npz", allow_pickle=False) as data:
            files[split] = dict(data)
    local, paired, independent = files.values()
    np.testing.assert_array_equal(local["hashes"], paired["hashes"])
    n = len(local["hashes"])
    rng = np.random.default_rng(seed_for(size, "heldout", 0, "dynamics"))
    bootstrap = rng.integers(n, size=(2000, n))
    rows = {}
    for j, policy in enumerate(CONTROLS):
        def statistics(data):
            events = data["events"][:, j]
            return dict(wins=int((events == 1).sum()), losses=int((events == -1).sum()),
                        timeouts=int((events == 0).sum()),
                        mean_score=float(data["rewards"][:, j].sum(1).mean()),
                        new_wins_over_idle=int(((events == 1) & (data["events"][:, 0] != 1)).sum()))

        a, b, c = [d["events"][:, j] for d in files.values()]
        diff = (a == 1).astype(float) - (b == 1)
        gap = float(diff.mean())
        tv = abs(float((a == 1).mean() - (c == 1).mean()))
        # Use native scoring on both distributions to isolate generation.
        # Pairing is safe because all 128 portable reset hashes were checked above.
        native_tv = abs(float((b == 1).mean() - (c == 1).mean()))
        mismatch = np.flatnonzero(a != b).tolist()

        def interval(x, y):
            delta = (x == 1).astype(float) - (y == 1)
            return np.quantile(delta[bootstrap].mean(1), [.025, .975]).tolist()
        rows[policy] = dict(port=statistics(local), paired=statistics(paired),
                            independent=statistics(independent), paired_success_delta=gap,
                            paired_bootstrap_95=interval(a, b),
                            independent_delta_95=interval(a, c), native_solver_delta_95=interval(b, c),
                            paired_event_agreement=float((a == b).mean()), disagreement_indices=mismatch,
                            independent_solve_tv=tv, tv_passed=tv <= .05,
                            native_solver_only_tv=native_tv, native_solver_tv_passed=native_tv <= .05)
    matrix = {f"{k}_{name}": value for k, data in files.items() for name, value in data.items()}
    np.savez_compressed(OUT / f"{size}-scores.npz", **matrix)
    return dict(episodes_per_policy=n, horizon=HORIZON, exact_paired_resets=n,
                exact_paired_hash=digest(local["hashes"].tolist()), policies=rows,
                action_sha256=digest([policies(size, i).tolist() for i in range(n)]),
                traces=sha(OUT / f"{size}-scores.npz"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", default="sml")
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    if args.native:
        native(args.sizes, args.count)
    else:
        config = read(OUT / "summary.json")["config"]
        if not 0 < args.count <= config["paired"]:
            parser.error("control count must fit the paired sweep")
        for size in args.sizes:
            if not args.reuse:
                subprocess.run([".venv-kinetix/bin/python", __file__, "--native", "--sizes", size,
                                "--count", str(args.count)], check=True,
                               env=dict(os.environ, PYTHONPATH="/work:/work/upstream/Kinetix"))
                port(size, args.count)
            write(OUT / f"{size}-controls.json", summarize(size))
