"""Score every archived H4 actor on 32 shared starts in unmodified CPU Kinetix."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from playgrad.files import read, sha
from reference.h4_curve import DEVELOPMENT, FRESH_SEED, LEVEL, panels, summarize

GAPS = panels(0.)[DEVELOPMENT:]
LAST, BATCH, HORIZON = 256, 2, 256
DIMS = (4, 32, 32, 1)
# Preserve the original 65-lane panel's trailing scalar lane for each copy.
# CPU vectorization can alter contact trajectories when that lane moves.
WIDTH = BATCH * (len(GAPS) + 1)
LANES = np.arange(BATCH * len(GAPS)).reshape(BATCH, -1)
LANES[:, -1] = np.arange(WIDTH-BATCH, WIDTH)
LANES = LANES.ravel()


def weights(path, update):
    """Load only the actor. Never read optimizer or critic data into inference."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["__meta__"].tobytes())
        if (meta["format"], meta["update"], meta["env_steps"]) != (
                "nablapo.ckpt/1", update, 256*update):
            raise ValueError(f"{path}: checkpoint identity mismatch")
        parts = [z[f"actor/['obs_norm'][{j}]"] for j in range(2)]
        shapes = [(4,), (4,)]
        for i, (m, n) in enumerate(zip(DIMS, DIMS[1:])):
            parts.extend(z[f"actor/['net'][{i}][{j}]"] for j in range(2))
            shapes.extend([(m, n), (n,)])
    if ([p.shape for p in parts] != shapes or np.any(parts[1] < 0)
            or any(p.dtype != np.float32 or not np.isfinite(p).all() for p in parts)):
        raise ValueError(f"{path}: invalid H4 weights")
    return parts


def batch_actor(actors):
    """Keep one-row matrix products as in playgrad.inference, across actors and gaps."""
    mean, var, *net = [np.stack(v)[:, None] for v in zip(*actors, strict=True)]
    scale = np.sqrt(var + 1e-8)

    def raw(x):
        x = np.clip((x-mean)/scale, -10., 10.)
        for i in range(0, len(net), 2):
            x = (x[..., None, :] @ net[i])[..., 0, :] + net[i+1]
            if i+2 < len(net):
                x = x*np.exp(-np.logaddexp(0., -x))
        return x[..., 0]

    return raw


def simulator():
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    initial, fixed, params = load_from_json_file(LEVEL)
    if params.max_timesteps != HORIZON or fixed.frame_skip != 2 or jax.default_backend() != "cpu":
        raise RuntimeError("Expected native 256-decision CPU H4")
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                           None, params, fixed, auto_reset=False)
    compute = env.compute_reward_info

    def capture_event(state, manifolds):
        event, info = compute(state, manifolds)
        return event, dict(info, hard_event=event)

    env.compute_reward_info = capture_event

    def reset(gap):
        x = initial.polygon.position[4, 0] - gap
        pos = initial.circle.position.at[1, 0].set(x)
        return initial.replace(circle=initial.circle.replace(position=pos))

    def obs(s):
        return jnp.concatenate((s.polygon.position[4] - s.circle.position[1],
                                s.polygon.velocity[4] - s.circle.velocity[1]))

    def step(key, state, action, active):
        _, nxt, reward, done, info = env.step(key, state, action, params)
        nxt = jax.tree.map(lambda a, b: jnp.where(active, a, b), nxt, state)
        return nxt, obs(nxt), reward, done, info["hard_event"], info["GoalR"]

    gaps = np.full(WIDTH, GAPS[0])
    gaps[LANES] = np.tile(GAPS, BATCH)
    base = jax.vmap(reset)(jnp.float32(gaps))
    start = np.asarray(jax.vmap(obs)(base))
    advance = jax.jit(jax.vmap(step, in_axes=(None, 0, 0, 0)))
    keys = [jax.random.PRNGKey(t) for t in range(HORIZON)]

    def rollout(actors):
        if not 1 <= len(actors) <= BATCH:
            raise ValueError("Invalid batch size")
        predict = batch_actor(actors)
        n = len(actors)*len(GAPS)
        idx = LANES[:n]
        active = np.zeros(WIDTH, bool)
        active[idx] = True
        state, features = base, start
        score, thrust, effort = np.zeros((3, WIDTH), np.float64)
        steps, events = np.zeros((2, WIDTH), np.int32)
        commands = np.zeros((WIDTH, 6), np.float32)
        for t in range(HORIZON):
            raw = predict(features[idx].reshape(len(actors), -1, 4)).reshape(-1)
            if not np.isfinite(raw).all():
                raise FloatingPointError(f"Nonfinite action at decision {t+1}")
            commands[idx, 4] = (np.clip(raw, -1., 1.) + 1.)/2
            if not t:
                opening = raw.copy()
                initial_thrust = commands[idx, 4]
            result = advance(keys[t], state, commands, active)
            state = result[0]
            features, reward, done, event, goal = jax.device_get(result[1:])
            if not np.isfinite(features[active]).all() or not np.isfinite(reward[active]).all():
                raise FloatingPointError(f"Nonfinite native score at decision {t+1}")
            if (np.any(goal[active] != (event[active] == 1)) or
                    np.any(done[active] != ((event[active] != 0) | (t+1 == HORIZON)))):
                raise RuntimeError(f"Unexpected native ending at decision {t+1}")
            applied = commands[active, 4].astype(np.float64)
            thrust[active] += applied
            effort[active] += applied**2
            score[active] += reward[active]
            steps[active] += 1
            events[active] = event[active]
            active = active & ~done
            if not active.any():
                break
        if active.any():
            raise RuntimeError("Unfinished H4 episode")
        rows = []
        for p, i in enumerate(idx):
            j = p % len(GAPS)
            event = int(events[i])
            rows.append(dict(variant=j, gap=float(GAPS[j]), steps=int(steps[i]), event=event,
                             success=event == 1, hazard=event == -1, terminated=bool(event),
                             truncated=event == 0, score=float(score[i]), effort=float(effort[i]),
                             thrust=float(thrust[i]), opening_raw=float(opening[p]),
                             opening_thrust_unclipped=(1.+float(opening[p]))*.5,
                             opening_thrust=float(initial_thrust[p])))
        return [rows[i:i+len(GAPS)] for i in range(0, n, len(GAPS))]

    return rollout


def transitions(stages):
    """Track both directions, including swaps hidden by an unchanged win count."""
    rows = []
    for before, after in zip(stages, stages[1:]):
        def winners(stage):
            return {r["variant"] for r in stage["fresh"]["rows"] if r["success"]}
        start, end = winners(before), winners(after)
        rows.append(dict(previous=before["update"], update=after["update"],
                         gained=sorted(end-start), lost=sorted(start-end), delta=len(end)-len(start)))
    return rows


def compare(stages, archived):
    saved = {s["update"]: s for s in archived["stages"]}
    fields = ("score", "effort", "thrust")
    errors = {k: 0. for k in fields}
    differences = []
    trials = 0
    for stage in stages:
        original = saved[stage["update"]]
        if original["actor_sha256"] != stage["snapshot_sha256"]:
            raise ValueError("Different checkpoint")
        for r, expected in zip(stage["fresh"]["rows"], original["fresh"]["rows"], strict=True):
            trials += 1
            for key, reference in expected.items():
                if key in fields:
                    errors[key] = max(errors[key], abs(r[key] - reference))
                if r[key] != reference:
                    differences.append(dict(update=stage["update"], gap=expected["variant"],
                                            field=key, actual=r[key], expected=reference))
    return dict(trials=trials, max_errors=errors, differences=differences)


def evaluate(run, first, last, preflight):
    start = time.monotonic()
    if first < 0 or last > LAST or first > last or (preflight and (first or last != LAST)):
        raise ValueError("Use an inclusive subset of 0..256 or all nine archived checkpoints")
    net = read(run/"policy_spec.json")["network"]
    if (net["family"], net["hist_dim"], net["goal_dim"], net["action_dim"], net["hidden"],
            net["activation"], net["norm"], net["input_norm"], net["input_norm_eps"]) != (
            "mlp", 4, 0, 1, [32, 32], "silu", "none", True, 1e-8):
        raise ValueError("Unexpected network")
    cfg = read(run/"config.json")["values"]
    if (cfg["task.env"], cfg["learner.num_envs"], cfg["learner.window.horizon"],
            cfg["run.updates"]) != ("thrust", 32, 8, LAST):
        raise ValueError("Expected native H4 pilot settings")
    files = []
    for update in range(first, last+1, 32 if preflight else 1):
        name = "actor" if preflight or not update else "full"
        path = run/f"ckpt/{name}_{update:06d}.npz"
        params = weights(path, update)
        other = run/f"ckpt/{'full' if name == 'actor' else 'actor'}_{update:06d}.npz"
        if other.exists():
            for a, b in zip(params, weights(other, update), strict=True):
                np.testing.assert_array_equal(a, b)
        files.append((update, path, sha(path), params))
    rollout = simulator()
    stages, batches = [], []
    for left in range(0, len(files), BATCH):
        batch = files[left:left+BATCH]
        before = time.monotonic()
        rows = rollout([a[-1] for a in batch])
        for (u, path, digest, _), outcomes in zip(batch, rows, strict=True):
            stages.append(dict(update=u, decisions=256*u, snapshot=path.name,
                               snapshot_sha256=digest, fresh=summarize(outcomes)))
        elapsed = time.monotonic()-before
        batches.append(dict(first=batch[0][0], last=batch[-1][0], seconds=elapsed))
        print(batch[-1][0], [sum(r["success"] for r in panel) for panel in rows],
              f"{elapsed:.3f}s", flush=True)
    result = dict(level=LEVEL, backend="kinetix_jax2d_cpu", fresh_seed=FRESH_SEED,
                  level_sha256=sha(f"upstream/Kinetix/kinetix/levels/{LEVEL}.json"),
                  sources_sha256=sha("locks/sources.txt"), policy_spec_sha256=sha(run/"policy_spec.json"),
                  elapsed_s=time.monotonic()-start, batches=batches, stages=stages,
                  transitions=transitions(stages))
    if preflight:
        path = run/"curve/native-curve.json"
        result["reference_sha256"] = sha(path)
        result["comparison"] = compare(stages, read(path))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--last", type=int, default=LAST)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    report = evaluate(args.run, args.first, args.last, args.preflight)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f:
        json.dump(report, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    if args.preflight and report["comparison"]["differences"]:
        raise SystemExit("Preflight comparison failed. Inspect comparison.differences.")
