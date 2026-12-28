"""Frozen H4 actor and critic with original Kinetix forward continuations on CPU."""

from collections import namedtuple
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.files import read

RUN = Path("reports/modal/native-nablapo-001/task")
LEVEL = "s/h4_thrust_aim"
GAMMA, NOISE, EPS = 0.99, 0.09, 1e-8
HORIZON = 256
GAP_SEED, PREFIX_SEED, NOISE_SEED = 883240, 883241, 883242
GAPS = np.random.default_rng(GAP_SEED).uniform(0.55, 1.55, 24).astype(np.float32)
Sim = namedtuple("Sim", "reset obs actor critic step")


def weights(run=RUN, update=256):
    """NumPy trees matching the upstream MLP actor, critic and normalizers."""
    run = Path(run)
    cfg = read(run / "config.json")["values"]
    control = {
        "task.env": "thrust",
        "learner.gamma": GAMMA,
        "learner.window.act_noise": NOISE,
        "learner.window.max_episode_steps": HORIZON,
        "learner.window.truncation_value": "next",
        "learner.critic.norm_eps": EPS,
        "learner.critic.state": "pre",
        "learner.critic.activation": "silu",
        "learner.critic.value_bound": False,
        "learner.actor.activation": "silu",
        "learner.actor.input_norm": True,
    }
    if any(cfg[k] != v for k, v in control.items()):
        raise ValueError("unexpected H4 training settings")
    with np.load(run / f"ckpt/full_{update:06d}.npz", allow_pickle=False) as z:

        def layers(name):
            return [tuple(z[f"{name}[{i}][{j}]"] for j in range(2)) for i in range(3)]

        actor = {
            "net": layers("actor/['net']"),
            "obs_norm": tuple(z[f"actor/['obs_norm'][{i}]"] for i in range(2)),
        }
        result = {
            "actor": actor,
            "critic": layers("critic/"),
            "cnorm": tuple(z[f"cnorm/[{i}]"] for i in range(3)),
        }
    if not all(np.isfinite(v).all() for v in jax.tree.leaves(result)):
        raise ValueError("nonfinite weights")
    return result


def network(params, norm, x):
    x = jnp.clip(
        (x - jnp.asarray(norm[0])) / jnp.sqrt(jnp.asarray(norm[1]) + EPS), -10.0, 10.0
    )
    for w, b in params[:-1]:
        x = jax.nn.silu(x @ jnp.asarray(w) + jnp.asarray(b))
    return (x @ jnp.asarray(params[-1][0]) + jnp.asarray(params[-1][1]))[..., 0]


def build(run=RUN, update=256):
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    tree = jax.device_put(weights(run, update))
    initial, fixed, params = load_from_json_file(LEVEL)
    if params.max_timesteps != HORIZON:
        raise ValueError("episode length mismatch")
    env = make_kinetix_env(
        ActionType.CONTINUOUS,
        ObservationType.SYMBOLIC_FLAT,
        None,
        params,
        fixed,
        auto_reset=False,
    )
    original = env.compute_reward_info

    def record(state, manifolds):
        event, info = original(state, manifolds)
        return event, {**info, "event": event}

    env.compute_reward_info = record

    def reset(gap):
        target = initial.polygon.position[4, 0] - gap
        positions = initial.circle.position.at[1, 0].set(target)
        return initial.replace(circle=initial.circle.replace(position=positions))

    def obs(s):
        return jnp.concatenate(
            (
                s.polygon.position[4] - s.circle.position[1],
                s.polygon.velocity[4] - s.circle.velocity[1],
            )
        )

    def actor(x):
        return network(tree["actor"]["net"], tree["actor"]["obs_norm"], x)

    def critic(x):
        return network(tree["critic"], tree["cnorm"], x)

    def step(state, raw):
        thrust = jnp.clip((raw + 1) * 0.5, 0.0, 1.0)
        action = jnp.zeros(6, jnp.float32).at[4].set(thrust)
        _, nxt, r, done, info = env.step(jax.random.PRNGKey(0), state, action, params)
        return nxt, r, info["event"], done

    return Sim(reset, obs, actor, critic, step)


@partial(jax.jit, static_argnums=0)
def continuations(sim, states, noise, delta):
    """Run through episode end. Unit-normal noise and raw-action offsets are [B,256]."""
    if noise.ndim != 2 or noise.shape[1] != HORIZON or noise.shape != delta.shape:
        raise ValueError("expected [batch,256] input arrays")

    def single(state, z, d):
        def turn(carry, actions):
            s, ended, total, discount, event, steps, first_r, one_step, score = carry
            normal, offset = actions
            raw = sim.actor(sim.obs(s)) + NOISE * normal + offset
            nxt, r, hard, done = sim.step(s, raw)
            kept = jax.tree.map(lambda a, b: jnp.where(ended, a, b), s, nxt)
            first = steps == 0
            q = r + jnp.where(hard != 0, 0.0, GAMMA * sim.critic(sim.obs(nxt)))
            result = (
                kept,
                ended | done,
                total + jnp.where(ended, 0.0, discount * r),
                jnp.where(ended, discount, GAMMA * discount),
                jnp.where(ended, event, hard),
                steps + (~ended).astype(jnp.int32),
                jnp.where(first, r, first_r),
                jnp.where(first, q, one_step),
                score + jnp.where(ended, 0.0, r),
            )
            return result, None

        init = (
            state,
            jnp.array(False),
            jnp.float32(0),
            jnp.float32(1),
            jnp.float32(0),
            jnp.int32(0),
            jnp.float32(0),
            jnp.float32(0),
            jnp.float32(0),
        )
        (last, done, total, discount, event, steps, first, one, score), _ = (
            jax.lax.scan(turn, init, (z, d))
        )
        value = sim.critic(sim.obs(last))
        return {
            "finite": total,
            "bootstrap": total + jnp.where(event == 0, discount * value, 0.0),
            "event": event,
            "steps": steps,
            "one_step": one,
            "first_reward": first,
            "score": score,
            "done": done,
            "last_value": value,
            "last_obs": sim.obs(last),
            "last_step": last.timestep,
        }

    return jax.vmap(single)(states, jnp.float32(noise), jnp.float32(delta))


AGES = (0, 8, 32, 128)
REPEATS = 32
ACTION_REPEATS = 16
THRUST = np.array([0.0, 0.5, 1.0], np.float32)
CHUNK = 160


def normal_table(seed, n):
    keys = jax.random.split(jax.random.PRNGKey(seed), HORIZON)
    return jax.vmap(
        lambda k: jax.random.normal(jax.random.fold_in(k, 7), (n,), dtype=jnp.float32)
    )(keys).T


def sample_states(sim):
    """One independent noisy history per gap. Never condition on future reward."""
    gaps = jnp.asarray(GAPS)
    start = jax.vmap(sim.reset)(gaps)
    live = jnp.ones(len(gaps), bool)

    def advance(carry, eps):
        state, mask = carry
        raw = sim.actor(jax.vmap(sim.obs)(state)) + NOISE * eps
        nxt, _, _, done = jax.vmap(sim.step)(state, raw)
        result = (nxt, mask & ~done)
        return result, result

    shocks = normal_table(PREFIX_SEED, len(gaps))[:, : max(AGES)].T
    _, (history, alive) = jax.lax.scan(advance, (start, live), shocks)
    ages = []
    ids = []
    groups = []
    for age in AGES:
        keep = np.flatnonzero(alive[age - 1] if age else live)
        source = jax.tree.map(lambda x, t=age - 1: x[t], history) if age else start
        groups.append(jax.tree.map(lambda x, ix=keep: x[ix], source))
        ids.extend(keep)
        ages.extend([age] * len(keep))
    states = jax.tree.map(lambda *xs: jnp.concatenate(xs), *groups)
    np.testing.assert_array_equal(states.timestep, ages)
    return states, np.array(ids), np.array(ages)


def check_gaps():
    from reference.h4_curve import FRESH_SEED

    # Compare physical start coordinates after float32 rounding as well as gap IDs.
    train = read("fixtures/variants.json")
    initial = read("fixtures/h4-scene.json")["env_state"]
    x = np.float32(initial["polygon"][4]["position"][0])
    blocked = [np.float32(r["reset"]["q"][6]) for r in train]
    blocked += [np.float32(initial["circle"][1]["position"][0])]
    for previous in (
        np.linspace(0.55, 1.55, 32),
        np.random.default_rng(FRESH_SEED).uniform(0.55, 1.55, 32),
    ):
        blocked.extend(x - previous.astype(np.float32))
    if len(set(x - GAPS)) != len(GAPS) or set(x - GAPS).intersection(blocked):
        raise ValueError("repeated development or training start")


def sample(run, out, update):
    import time
    from importlib.metadata import version

    from playgrad.files import write

    start = time.monotonic()
    check_gaps()
    sim = build(run, update)
    states, index, ages = sample_states(sim)
    obs = jax.vmap(sim.obs)(states)
    means = np.asarray(sim.actor(obs))
    values = np.asarray(sim.critic(obs))
    data = {
        "obs": np.asarray(obs),
        "mean": means,
        "value": values,
        "index": index,
        "age": ages,
    }
    n = len(index)
    print("eligible states", n, "setup", time.monotonic() - start, flush=True)
    stream_id = np.array(
        [AGES.index(age) * len(GAPS) + i for age, i in zip(ages, index, strict=True)]
    )
    paths = normal_table(NOISE_SEED, len(AGES) * len(GAPS) * REPEATS)
    paths = np.asarray(paths).reshape(-1, REPEATS, HORIZON)[stream_id]
    # Use identical post-decision noise for all three fixed first-action probes.
    paired = np.tile(paths[:, :ACTION_REPEATS], (1, len(THRUST), 1))
    paired[:, :, 0] = 0.0
    noise = np.concatenate((paths, paired), axis=1)
    delta = np.zeros_like(noise)
    delta[:, REPEATS:, 0] = np.repeat(2 * THRUST - 1, ACTION_REPEATS) - means[:, None]
    count = noise.shape[1]
    all_states = np.repeat(np.arange(n), count)
    noise = noise.reshape(-1, HORIZON)
    delta = delta.reshape(-1, HORIZON)
    batches = []
    for b in range(0, n * count, CHUNK):
        ids = np.minimum(np.arange(b, b + CHUNK), n * count - 1)
        selected = jax.tree.map(lambda x, idx=all_states[ids]: x[idx], states)
        result = jax.device_get(continuations(sim, selected, noise[ids], delta[ids]))
        if not np.all(result["done"]) or not all(
            np.isfinite(x).all() for x in result.values()
        ):
            raise ValueError("unfinished or nonfinite continuation")
        batches.append(result)
        if len(batches) % 5 == 1:
            print(
                "sampled",
                min(b + CHUNK, n * count),
                "of",
                n * count,
                "in",
                round(time.monotonic() - start, 2),
                flush=True,
            )
    for key in batches[0]:
        x = np.concatenate([r[key] for r in batches])[: n * count]
        x = x.reshape(n, count, *x.shape[1:])
        data["mc_" + key] = x[:, :REPEATS]
        data["action_" + key] = x[:, REPEATS:].reshape(
            n, len(THRUST), ACTION_REPEATS, *x.shape[2:]
        )
    np.savez_compressed(out / "continuations.npz", **data)
    write(
        out / "native.json",
        {
            "jax": jax.__version__,
            "jax2d": version("jax2d"),
            "platform": jax.default_backend(),
            "seconds": time.monotonic() - start,
            "update": update,
            "states": n,
            "paths": n * count,
            "level": LEVEL,
            "gaps": GAPS.tolist(),
            "ages": list(AGES),
            "gap_seed": GAP_SEED,
            "prefix_seed": PREFIX_SEED,
            "noise_seed": NOISE_SEED,
            "repeats": REPEATS,
            "action_repeats": ACTION_REPEATS,
            "thrust": THRUST.tolist(),
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--update", type=int, default=256)
    args = parser.parse_args()
    sample(args.run, args.out, args.update)
