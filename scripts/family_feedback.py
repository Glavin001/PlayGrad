"""Run the released learner, then freeze and score its EMA actors on the native engine.

This is a postflight inside the original wall-clock envelope. Never calls Jax2D,
trains a second time, changes the learner or sends a reference trajectory to an actor.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from playgrad.supervisor import run
from scripts.official_nabla import require


def select(nominal, updates, *, partial=False):
    """Select before any original-simulator observation. Earliest tie wins."""
    values = nominal["results"]
    require(set(map(int, values)) == set(updates[1:]) and updates[0] == 0, "evaluation cadence drift")
    require(all(np.isfinite(x["return"]) and x["actor"] == "ema" for x in values.values()),
            "expected finite nominal EMA evaluations")
    return {**({"final": None, "last_saved": updates[-1]} if partial else {"final": updates[-1]}),
            "peak": max(updates[1:], key=lambda u: values[str(u)]["return"]),
            "rule": "highest training-simulator nominal return over trained EMA checkpoints, earliest tie"}


def feedback(level, actors, advance):
    import jax
    import jax.numpy as jnp
    from playgrad.observations import initial_contacts, make_observer
    from scripts.transfer_drift import predict

    n = len(actors)
    render = jax.jit(jax.vmap(make_observer(level, "symbolic_flat"), in_axes=(0, 0, None)))
    # The flat renderer uses no entity-attention masks.
    mask = jnp.asarray(initial_contacts(level))
    q, v = (np.tile(np.asarray(level.reset()[k], np.float32), (n, 1)) for k in ("q", "v"))
    frames = [dict(q=[q[i]], v=[v[i]], observations=[], actions=[], rewards=[], events=[],
                   contacts=[], scores=[]) for i in range(n)]
    live = np.ones(n, dtype=bool)
    for _ in range(level.params["max_timesteps"]):
        obs = np.asarray(render(jnp.float32(q), jnp.float32(v), mask))
        actions = np.zeros((n, 6), np.float32)
        for i in np.flatnonzero(live):
            actions[i] = predict(actors[i], obs[i])
        q, v, rewards, events, scores, contacts = advance(actions, live)
        for i in np.flatnonzero(live):
            for k, field in zip(frames[i], (q, v, obs, actions, rewards, events, contacts, scores), strict=True):
                frames[i][k].append(field[i])
        live &= events == 0
        if not live.any():
            break
    return [{k: np.asarray(v) for k, v in trace.items()} for trace in frames]


def deploy(target, level, advance, out, *, updates=None):
    from scripts.boundary_replay import UPDATES, load_actor

    updates = UPDATES if updates is None else tuple(updates)
    require(len(updates) >= 2 and updates == UPDATES[:len(updates)], "invalid release cadence")
    policy = read(target / "policy_spec.json")
    task = level.level_id
    chosen = select(read(target / "eval_bench_nominal.json"), updates, partial=updates != UPDATES)
    out.mkdir()
    write(out / "selection.json", chosen)
    files = [target / "ckpt" / f"actor_{u:06d}.npz" for u in updates]
    actors = [load_actor(path, policy, u, task) for u, path in zip(updates, files, strict=True)]
    episodes = feedback(level, actors, advance)
    rows = []
    for u, ckpt, ep in zip(updates, files, episodes, strict=True):
        require(all(np.isfinite(x).all() for x in ep.values()), "nonfinite policy replay")
        steps = len(ep["events"])
        event = int(ep["events"][-1])
        require(not ep["events"][:-1].any() and (event or steps == level.params["max_timesteps"]),
                "incomplete episode")
        path = out / f"{u:06d}.npz"
        np.savez_compressed(path, **ep)
        rows.append(dict(update=u, actor=sha(ckpt), trace=sha(path), steps=steps,
                         event={1:"goal", -1:"hazard", 0:"timeout"}[event], score=float(ep["scores"][-1])))
    return dict(task=task, rows=rows, selection=chosen, policy=sha(target / "policy_spec.json"))


def worker(target):
    from scripts import bench_worker
    from scripts.boundary_replay import compiled_advance, device_engine, UPDATES
    from playgrad.levels import Level
    from playgrad.transfer import FAMILY_SCENES

    spec = read("official.json")
    require(spec["task"] in FAMILY_SCENES and spec["frozen_feedback"] and
            os.environ["PLAYGRAD_CHECK"] == "bench-transfer", "Unexpected task")
    bench_worker.worker(target)
    start = time.monotonic()
    training = read(target / "evaluation.json")
    build = dict(spec, key=training["engine"]["key"], version=training["engine"]["version"])
    level = Level(spec["task"])
    engine, diagnostics, runtime = device_engine(level, build, False)
    result = deploy(target / "bench", level, compiled_advance(engine, len(UPDATES)), target / "feedback")
    counts = diagnostics()
    require(counts["fwd_calls"] > 0 and counts["bwd_calls"] == 0, "unexpected inference path")
    result.update(runtime=runtime, diagnostics=counts, seconds=time.monotonic()-start)
    write(target / "feedback/result.json", result)


if __name__ == "__main__":
    out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
    require(out.parent == Path("/outputs") and out.name not in ("", ".", ".."), "invalid run id")
    if sys.argv[1:] == ["--child"]:
        worker(out)
    else:
        require(len(sys.argv) == 1, "unexpected arguments")
        left = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
        run([sys.executable, __file__, "--child"], out, min(600, left))
