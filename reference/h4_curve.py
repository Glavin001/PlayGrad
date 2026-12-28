"""Replay frozen closed-loop H4 checkpoints in pinned Kinetix/Jax2D on CPU.

From the Linux dev service, use a separate destination for this report.

PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python reference/h4_curve.py RUN_DIR OUT_DIR
"""
import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from playgrad.inference import load

FRESH_SEED = 732255
LEVEL = "s/h4_thrust_aim"
DEVELOPMENT = 33


def panels(canonical):
    development = np.r_[canonical, np.linspace(.55, 1.55, 32)]
    fresh = np.random.default_rng(FRESH_SEED).uniform(.55, 1.55, 32)
    return np.r_[development, fresh]


def updates(run):
    cfg = read(run / "config.json")["values"]
    if cfg["task.env"] != "thrust" or cfg["task.family"] != "playgrad_cuda":
        raise ValueError("Expected a closed-loop PlayGrad H4 actor")
    final = (read(run / "resume.json")["final_update"] if (run / "resume.json").exists()
             else cfg["run.updates"])
    checkpoints = sorted(int(p.stem.split("_")[1]) for p in (run / "ckpt").glob("actor_*.npz"))
    if final <= 0 or checkpoints != list(range(0, final, 32)) + [final]:
        raise ValueError(f"Expected 32-update actor checkpoints from 0 through {final}, found {checkpoints}")
    return checkpoints


def summarize(rows):
    return dict(trials=len(rows), successes=sum(r["success"] for r in rows),
                hazards=sum(r["event"] == -1 for r in rows),
                timeouts=sum(r["truncated"] for r in rows),
                average_score=float(np.mean([r["score"] for r in rows])),
                average_steps=float(np.mean([r["steps"] for r in rows])),
                average_effort=float(np.mean([r["effort"] for r in rows])),
                average_thrust=float(np.mean([r["thrust"] for r in rows])),
                rows=rows)


def endpoints(stages):
    return [dict(actor=label, **{k: row[k] for k in ("gap", "variant", "steps", "score", "success")})
            for label, stage in (("initial", stages[0]), ("trained", stages[-1]))
            for row in stage["development"]["rows"]]


def simulator():
    """Vmap independent native worlds. Only actor features and outcomes reach NumPy."""
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    initial, fixed, params = load_from_json_file(LEVEL)
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                           None, params, fixed, auto_reset=False)
    reward_info = env.compute_reward_info

    def capture_event(state, manifolds):
        event, info = reward_info(state, manifolds)
        return event, dict(info, hard_event=event)

    env.compute_reward_info = capture_event
    x = initial.polygon.position[4, 0]
    gaps = panels(float(x - initial.circle.position[1, 0]))

    def reset(index, gap):
        target = jnp.where(index == 0, initial.circle.position[1, 0], x - gap)
        position = initial.circle.position.at[1, 0].set(target)
        return initial.replace(circle=initial.circle.replace(position=position))

    def obs(s):
        return jnp.concatenate((s.polygon.position[4] - s.circle.position[1],
                                s.polygon.velocity[4] - s.circle.velocity[1]))

    def step(key, state, action, active):
        _, nxt, reward, done, info = env.step(key, state, action, params)
        nxt = jax.tree.map(lambda a, b: jnp.where(active, a, b), nxt, state)
        return nxt, obs(nxt), reward, done, info["hard_event"], info["GoalR"]

    batch = jax.vmap(reset)(jnp.arange(len(gaps)), jnp.float32(gaps))
    start = np.asarray(jax.vmap(obs)(batch))
    advance = jax.jit(jax.vmap(step, in_axes=(None, 0, 0, 0)))

    def rollout(predict):
        state, features = batch, start
        active = np.ones(len(gaps), bool)
        rows = [dict(variant=i if i < DEVELOPMENT else i - DEVELOPMENT, gap=float(g),
                     score=0., effort=0., thrust=0., steps=0)
                for i, g in enumerate(gaps)]
        actions = np.zeros((len(gaps), 6), np.float32)
        for t in range(params.max_timesteps):
            live = np.flatnonzero(active)
            # Match reference/validate.py's scalar NumPy actor, including normalization.
            for i in live:
                actions[i, 4] = (predict(features[i])[0] + 1) / 2
            result = advance(jax.random.PRNGKey(t), state, actions, active)
            state = result[0]
            features, reward, done, event, goal = jax.device_get(result[1:])
            if not np.isfinite(reward[live]).all() or not np.isfinite(features[live]).all():
                raise FloatingPointError(f"Nonfinite native result at decision {t + 1}")
            for i in live:
                row = rows[i]
                strength = float(actions[i, 4])
                row["thrust"] += strength
                row["effort"] += strength * strength
                row["score"] += float(reward[i])
                if bool(goal[i]) != (event[i] == 1) or bool(done[i]) != bool(
                        event[i] or t + 1 == params.max_timesteps):
                    raise RuntimeError(f"Invalid native ending for trial {i} at decision {t + 1}")
                if done[i]:
                    active[i] = False
                    row.update(steps=t + 1, event=int(event[i]), success=bool(goal[i]),
                               terminated=bool(event[i]), truncated=not bool(event[i]))
            if not active.any():
                break
        if active.any():
            raise RuntimeError("Unfinished native trial")
        return rows

    return rollout


def evaluate(run, out):
    if run.resolve() == out.resolve():
        raise ValueError("Choose a separate output directory to preserve the original run")
    checkpoints = updates(run)
    rollout = simulator()
    stages = []
    for update in checkpoints:
        rows = rollout(load(run, update))
        stage = dict(update=update, actor_sha256=sha(run / f"ckpt/actor_{update:06d}.npz"),
                     canonical=rows[0]["success"], development=summarize(rows[:DEVELOPMENT]),
                     fresh=summarize(rows[DEVELOPMENT:]))
        stages.append(stage)
        print(update, "development", stage["development"]["successes"], "fresh",
              stage["fresh"]["successes"], flush=True)
    report = dict(level=LEVEL, backend="kinetix_jax2d", action="continuous", fresh_seed=FRESH_SEED,
                  effort="sum of squared thrust strengths until first done",
                  thrust="sum of thrust strengths until first done", score="sum of native rewards",
                  level_sha256=sha(f"upstream/Kinetix/kinetix/levels/{LEVEL}.json"),
                  sources_sha256=sha("locks/sources.txt"), stages=stages)
    write(out / "native-curve.json", report)
    write(out / "original.json", endpoints(stages))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evaluate(args.run, args.out)
