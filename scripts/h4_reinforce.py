"""One CPU-only full-episode REINFORCE comparison in pinned Kinetix/Jax2D."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from nablapo.core import checkpoint
from nablapo.nets import actor

from playgrad.files import read, sha, write
from playgrad.inference import load
from reference import h4_curve

SOURCE = Path("reports/modal/native-nablapo-001/task")
VARIANTS = Path("fixtures/variants.json")
N, LIMIT, SEED = 32, 256, 92
BUDGET, INTERVAL = 65536, 8192
SIGMA, GAMMA = .09, .99
SPEC = actor.ActorSpec("mlp", 4, 0, 1, hidden=(32, 32), activation="silu", init="he", input_norm=True)
policy, _, _ = actor.make(SPEC)


def streams(count):
    """Same initial rotation and noise keys as playgrad.ppo.initial / matched collect."""
    rng = jax.random
    key = rng.split(rng.PRNGKey(SEED), 3)[0]
    key, reset = rng.split(rng.fold_in(key, 0))

    def draw(k):
        return rng.randint(rng.split(k)[0], (N,), 0, count)

    def rotate(pool, k):
        offset = rng.randint(rng.split(k)[0], (), 0, N)
        return pool[(jnp.arange(N) + offset) % N]

    def window(key, _):
        key, roll, shuffle = rng.split(key, 3)
        sampler, roll = rng.split(roll)
        z = jax.vmap(lambda k: rng.normal(rng.fold_in(k, 7), (N, 1)))(rng.split(roll, 8))
        return key, (draw(rng.fold_in(shuffle, 11)), sampler, z)

    _, (pools, samplers, z) = jax.lax.scan(window, key, None, length=BUDGET // (8*N))
    initial = draw(rng.fold_in(reset, 5))
    # A full batch starts at decision d using the rotation from the preceding
    # 256-decision block. After first contact the noise stream packs live lanes.
    prior = jnp.concatenate([initial[None], pools[:-1]])
    ids = jnp.concatenate([rotate(initial, reset)[None], jax.vmap(rotate)(prior, samplers)])
    return np.asarray(ids), np.asarray(z).reshape(-1)


def weights(rewards, lengths):
    """Discounted episodic objective: score at t weighted by gamma^t G_t."""
    if np.any(lengths < 1) or np.any(lengths > len(rewards)):
        raise ValueError("Every selected episode must have a valid ending")
    carry = np.zeros(len(lengths))
    result = np.zeros_like(rewards, dtype=np.float32)
    for t in reversed(range(len(rewards))):
        carry = np.where(t < lengths, rewards[t] + GAMMA*carry, 0.)
        result[t] = (GAMMA**t)*carry
    return result


def loss(net, moments, obs, sampled, weight, episodes):
    """Only differentiate the Gaussian log probability before actuator clipping."""
    x, a, w = jax.lax.stop_gradient((obs, sampled, weight))
    mean = policy({"net": net, "obs_norm": moments}, x, x[..., :0])[..., 0]
    # The omitted log normalizing constant has zero derivative for fixed sigma.
    return .5 * jnp.sum(w * jnp.square((a - mean)/SIGMA)) / episodes


def width(remaining):
    """Reserve a whole 256-decision episode per lane, except a lone final tail."""
    if remaining <= 0:
        raise ValueError("No decisions left")
    return min(N, max(1, remaining // LIMIT))


def simulator():
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    initial, fixed, params = load_from_json_file(h4_curve.LEVEL)
    if params.max_timesteps != LIMIT or fixed.frame_skip != 2:
        raise ValueError("Unexpected physical horizon")
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                           None, params, fixed, auto_reset=False)
    reward_info = env.compute_reward_info

    def capture(s, manifolds):
        event, info = reward_info(s, manifolds)
        return event, dict(info, hard_event=event)

    env.compute_reward_info = capture

    def reset(target):
        position = initial.circle.position.at[1, 0].set(target)
        return initial.replace(circle=initial.circle.replace(position=position))

    def step(s, command, key):
        controls = jnp.zeros(6).at[4].set(jnp.clip(.5*(1.+command), 0., 1.))
        _, nxt, reward, done, info = env.step(key, s, controls, params)
        return nxt, reward, done, info["hard_event"], info["GoalR"]

    def features(s):
        return jnp.concatenate((s.polygon.position[4] - s.circle.position[1],
                                s.polygon.velocity[4] - s.circle.velocity[1]))

    @jax.jit
    def advance(s, p, noise, t, live):
        x = jax.vmap(features)(s)
        mean = policy(p, x, x[..., :0])[:, 0]
        raw = mean + SIGMA*noise
        nxt, r, done, event, goal = jax.vmap(step, (0, 0, None))(s, raw, jax.random.PRNGKey(t))
        def hold(new, old):
            return jnp.where(live.reshape((N,) + (1,)*(new.ndim-1)), new, old)
        nxt = jax.tree.map(hold, nxt, s)
        return nxt, (x, mean, raw, r, done, event, goal)

    return jax.jit(jax.vmap(reset)), advance


def collect(sim, params, targets, z, n):
    """Frozen behavior policy, one trajectory per physical lane. No auto-resets."""
    reset, advance = sim
    state = reset(targets)
    live = np.arange(N) < n
    lengths = np.zeros(N, np.int32)
    events = np.zeros(N, np.int32)
    data = {k: np.zeros((LIMIT, N) + tail, np.float32)
            for k, tail in (("obs", (4,)), ("mean", ()), ("raw", ()), ("reward", ()))}
    used = 0
    for t in range(LIMIT):
        if not live.any() or used == len(z):
            break
        noise = np.zeros(N, np.float32)
        noise[live] = z[used:used+live.sum()]
        used += int(live.sum())
        state, row = advance(state, params, noise, t, live)
        obs, mean, raw, r, done, event, goal = jax.device_get(row)
        for k, value in zip(data, (obs, mean, raw, r), strict=True):
            if not np.isfinite(value[live]).all():
                raise FloatingPointError(k)
            data[k][t, live] = value[live]
        if (np.any(done[live] != ((event[live] != 0) | (t+1 == LIMIT)))
                or np.any(goal[live] != (event[live] == 1))):
            raise RuntimeError("Invalid ending")
        lengths[live] += 1
        events[live] = event[live]
        live &= ~done
    # A partial trajectory is never included in an update, even its input statistics.
    if live.any() and (n != 1 or used != len(z)):
        raise RuntimeError("Unexpected partial batch")
    return data, lengths, events, bool(live.any())


def update_moments(moments, count, obs):
    """Pool exact pre-action moments, equivalent to NablaPO's count normalizer."""
    mean, var = map(np.asarray, moments)
    total = count + len(obs)
    delta = obs.mean(0) - mean
    v = var*count + obs.var(0)*len(obs) + delta**2*count*len(obs)/total
    return (mean + delta*len(obs)/total, v/total), total


def make_update():
    optim = optax.chain(optax.clip_by_global_norm(1.), optax.clip(.1),
                        optax.scale_by_adam(b1=.9, b2=.95))

    @jax.jit
    def update(net, moments, state, x, a, w, n, spent):
        grad = jax.grad(loss)(net, moments, x, a, w, n)
        delta, state = optim.update(grad, state, net)
        lr = optax.cosine_decay_schedule(.0002, BUDGET, alpha=.1)(spent)
        delta = jax.tree.map(lambda d: -lr*d, delta)
        after = optax.apply_updates(net, delta)
        return after, state, (optax.global_norm(grad), optax.global_norm(delta), lr)

    return optim.init, update


def train(out, *, dense=False):
    start = time.monotonic()
    start_file = SOURCE/"ckpt/actor_000000.npz"
    trial = read(SOURCE/"trial.json")
    variants = read(VARIANTS)
    if (trial["seed"], trial["noise"], trial["decisions"], trial["worlds"]) != (SEED, SIGMA, BUDGET, N):
        raise ValueError("Comparison changed")
    original_run = json.loads((SOURCE/"run.jsonl").read_text().splitlines()[0])
    if sha(VARIANTS) != original_run["task"]["variants_sha256"]:
        raise ValueError("Changed training pool")
    (out/"ckpt").mkdir()
    shutil.copyfile(SOURCE/"policy_spec.json", out/"policy_spec.json")
    shutil.copyfile(start_file, out/"ckpt"/start_file.name)
    template = actor.init(jax.random.PRNGKey(SEED), SPEC)
    params = checkpoint.restore(checkpoint.read(start_file)[0], "actor", template)
    ids, z = streams(len(variants))
    if ids[0].tolist() != [i for t, k, i in trial["first_starts"]]:
        raise ValueError("Reset IDs drifted")
    targets = np.float32([v["reset"]["q"][6] for v in variants])
    sim = simulator()
    init, update = make_update()
    opt = init(params["net"])
    count, spent, fitted = 1e-4, 0, 0
    batches, snapshots, episodes = [], [], []
    trace = {}
    seen = set()

    def record(tick):
        # Dense actor IDs count completed optimizer steps. The archived
        # matched evaluator counts 256-decision blocks, even inside a batch.
        label = fitted if dense else tick // 256
        path = out / f"ckpt/actor_{label:06d}.npz"
        meta = dict(method="reinforce", decisions=tick, update=label,
                    optimizer_steps=fitted, fitted_decisions=int(count))
        if tick:
            checkpoint.save(path, {"actor": params}, meta)
        row = dict(**meta, actor_sha256=sha(path))
        if dense:
            # At a complete-batch boundary no simulator lanes remain active.
            # streams() is deterministic from the seed, pool and live offset.
            full = out / f"ckpt/full_{label:06d}.npz"
            trees = dict(actor=params, opt_actor=opt, obs_count=np.float64(count),
                         seed=np.int32(SEED), decisions=np.int64(tick))
            checkpoint.save(full, trees, dict(**meta, variants_sha256=sha(VARIANTS)))
            row["full_sha256"] = sha(full)
        snapshots.append(row)

    record(0)
    while spent < BUDGET:
        n = width(BUDGET - spent)
        batch_ids = ids[spent // 256]
        data, lengths, events, censored = collect(sim, params, targets[batch_ids], z[spent:], n)
        mask = np.arange(LIMIT)[:, None] < lengths
        if spent == 0:
            first_thrust = float(np.clip(.5*(data["raw"][:8] + 1.), 0., 1.).mean())
            # The first 32 observations coincide. After stepping, physical
            # divergence changes the sampled mean even with identical noise.
            states = [variants[i]["reset"] for i in batch_ids]
            q, v = (np.float32([s[k] for s in states]) for k in ("q", "v"))
            initial = np.column_stack([a[:, :2] - a[:, 6:8] for a in (q, v)])
            np.testing.assert_array_equal(data["obs"][0], initial)
            expected = load(SOURCE, 0, raw=True)(initial)[:, 0] + SIGMA*z[:N]
            np.testing.assert_allclose(data["raw"][0], expected, atol=1e-7, rtol=0)
            np.testing.assert_allclose(data["raw"][mask] - data["mean"][mask],
                                       SIGMA*z[:int(mask.sum())], atol=1e-7, rtol=0)
        for key, array in data.items():
            trace.setdefault(key, []).append(array[mask])
        used = int(lengths.sum())
        for lane in range(n):
            index = int(batch_ids[lane])
            seen.add(index)
            episodes.append(dict(batch=len(batches), lane=lane, variant=index,
                                 length=int(lengths[lane]), event=int(events[lane]),
                                 score=float(data["reward"][:, lane].sum(dtype=np.float64)),
                                 censored=censored))
        log = dict(start=spent, decisions=used, lanes=n, unique_resets=len(seen),
                   padded_lanes=int(N*lengths.max()-used),
                   wins=int((events == 1).sum()), hazards=int((events == -1).sum()),
                   timeouts=int(((events == 0) & (lengths == LIMIT)).sum()),
                   incomplete=int(censored), mean_thrust=float(np.clip(.5*(data["raw"][mask]+1), 0, 1).mean()),
                   saturation=float((np.abs(data["raw"][mask]) >= 1).mean()))
        end = spent + used
        if not spent < end <= BUDGET:
            raise RuntimeError("Unexpected interaction count")
        boundary = (spent//INTERVAL+1)*INTERVAL
        if not dense and boundary < end:
            record(boundary)  # This frozen batch was still in flight.
        if not censored:
            w = np.zeros_like(data["raw"])
            w[:, :n] = weights(data["reward"][:, :n], lengths[:n])
            net, opt, metrics = update(params["net"], params["obs_norm"], opt,
                                       data["obs"], data["raw"], w, n, spent)
            grad_norm, change, lr = map(float, metrics)
            moments, count = update_moments(params["obs_norm"], count, data["obs"][mask])
            params = dict(net=net, obs_norm=moments)
            if not all(np.isfinite(x).all() for x in jax.tree.leaves((metrics, params, opt))):
                raise FloatingPointError("Nonfinite actor or optimizer")
            fitted += 1
            log.update(gradient_norm=grad_norm, actor_delta_norm=change, lr=lr, optimizer_step=fitted)
        if dense and not censored:
            record(end)
        elif not dense and boundary == end:
            record(boundary)
        spent = end
        log["elapsed_s"] = time.monotonic() - start
        batches.append(log)
        print(spent, "decisions", fitted, "updates", log["wins"], "wins", flush=True)
    np.savez_compressed(out/"samples.npz", **{k: np.concatenate(v) for k, v in trace.items()})
    write(out/"episodes.json", episodes)
    completed = [e for e in episodes if not e["censored"]]
    info = dict(seed=SEED, decisions=spent, fitted_decisions=int(count),
                optimizer_steps=fitted, unique_resets=len(seen), episodes_started=len(episodes),
                completed=len(completed), censored=len(episodes)-len(completed),
                early_decisions=sum(min(e["length"], 26) for e in episodes),
                wins=sum(e["event"] == 1 for e in completed),
                hazards=sum(e["event"] == -1 for e in completed),
                timeouts=sum(e["event"] == 0 for e in completed),
                first_thrust=first_thrust, archived_first_thrust=trial["first_thrust"],
                batches=batches, checkpoints=snapshots,
                backend="kinetix_jax2d_cpu", jax=jax.__version__, sigma=SIGMA, gamma=GAMMA,
                network_parameters=sum(x.size for x in jax.tree.leaves(params["net"])),
                elapsed_s=time.monotonic()-start, paid_compute_usd=0,
                sha256={str(p): sha(p) for p in [start_file, VARIANTS, "locks/sources.txt",
                                                 "scripts/h4_reinforce.py", "reference/h4_curve.py"]})
    if dense:
        info["cadence"] = "optimizer_steps"
    write(out/"training.json", info)
    return info


def evaluate(out, info):
    start = time.monotonic()
    rollout = h4_curve.simulator()
    original = read(SOURCE/"curve/native-curve.json")
    if original["fresh_seed"] != h4_curve.FRESH_SEED or original["level_sha256"] != sha(
            f"upstream/Kinetix/kinetix/levels/{h4_curve.LEVEL}.json"):
        raise ValueError("Reference panel drift")
    stages = []
    dense = info.get("cadence") == "optimizer_steps"
    if dense:
        expected = [0] + [b["start"] + b["decisions"] for b in info["batches"] if not b["incomplete"]]
        if [ck["decisions"] for ck in info["checkpoints"]] != expected:
            raise ValueError("Missing complete-batch checkpoint")
    elif len(info["checkpoints"]) != len(original["stages"]):
        raise ValueError("Missing decision checkpoint")
    for i, ck in enumerate(info["checkpoints"]):
        ref = original["stages"][0 if dense else i]
        label = ck["update"]
        if label != (i if dense else ref["update"]) or ck["actor_sha256"] != sha(out/f"ckpt/actor_{label:06d}.npz"):
            raise ValueError("Actor or checkpoint cadence mismatch")
        rows = rollout(load(out, label))
        panel = ref["development"]["rows"] + ref["fresh"]["rows"]
        if [r["gap"] for r in panel] != [r["gap"] for r in rows]:
            raise ValueError("Evaluation gaps drifted")
        if label == 0 and panel != rows:
            raise ValueError("Initial reference result drifted")
        dev, fresh = rows[:h4_curve.DEVELOPMENT], rows[h4_curve.DEVELOPMENT:]
        x = np.float32([[r["gap"], 3.725, 0, 0] for r in fresh])
        sat = float(np.mean(np.abs(load(out, label, raw=True)(x)) >= 1))
        stages.append(dict(**ck, canonical=rows[0]["success"], fresh_start_saturation=sat,
                           development=h4_curve.summarize(dev), fresh=h4_curve.summarize(fresh)))
        print(ck["decisions"], "decisions", stages[-1]["fresh"]["successes"], "fresh wins")
    crossed = next((s["decisions"] for i, s in enumerate(stages) if i >= 2 and
                    all(q["fresh"]["successes"] >= 26 for q in stages[i-2:i+1])), None)
    report = dict(level=h4_curve.LEVEL, backend="kinetix_jax2d_cpu",
          reference=sha(SOURCE/"curve/native-curve.json"), fresh_seed=h4_curve.FRESH_SEED,
          stages=stages, threshold_decisions=crossed, elapsed_s=time.monotonic()-start)
    if dense:
        # The original threshold uses consecutive fixed-decision checks only.
        report["cadence"] = "optimizer_steps"
        del report["threshold_decisions"]
    write(out/"evaluation.json", report)


if __name__ == "__main__":
    from playgrad.supervisor import run
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dense", action="store_true", help="Save and score initialization and each real optimizer update")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        evaluate(args.out, train(args.out, dense=args.dense))
    else:
        cmd = [sys.executable, "scripts/h4_reinforce.py", str(args.out), "--child"]
        run(cmd + (["--dense"] if args.dense else []), args.out)
