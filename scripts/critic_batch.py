"""Reconstruct the actual native h4 training windows and isolate critic readout.

Restores checkpoint u-1 for each transition batch u. Assumes the recorded
continuous reset pool, no stream/collector and unmodified exploration settings.
No training, mutation of saved state, or remote execution.
"""

import argparse
from operator import itemgetter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core.trainer import actor_spec_for, jax_setup
from nablapo.core.tree import tree_where
from nablapo.core.windows import make_window
from nablapo.nets import actor, critic

from playgrad.engine import Engine, load_case
from playgrad.files import sha, write
from playgrad.gpu_task import ThrustControl, load_variants
from scripts.critic_direction import CPU, H, N, config, restore, traced

FIRST, LAST = 129, 144
UPDATES = tuple(range(FIRST, LAST + 1))


def read_tape(run):
    with np.load(run / "windows.npz", allow_pickle=False) as z:
        return {k: z[k][:LAST] for k in z.files}


def stream(seed, variants):
    """Match trainer.py env-kind resets, policy noise and target-update keys."""
    rand = jax.random

    def draw(pool, sample):
        key, rows = rand.split(pool)
        indices = rand.randint(key, (N,), 0, variants)
        offset = rand.randint(rand.split(sample)[0], (), 0, N)
        selected = (jnp.arange(N) + offset) % N
        return indices[selected], rand.split(rows, N)[selected]

    def body(c, _):
        k, pool = c
        k, actor_key, critic_key = rand.split(k, 3)
        sample, window = rand.split(actor_key)
        reset = draw(pool, sample)
        next_pool = rand.fold_in(critic_key, 11)
        noise = jax.vmap(lambda z: rand.normal(rand.fold_in(z, 7), (N, 1)))(rand.split(window, H))
        return (k, next_pool), (reset, window, rand.fold_in(actor_key, 2), noise)

    key = rand.fold_in(rand.split(rand.PRNGKey(seed), 3)[0], 0)
    key, reset = rand.split(key)
    pool = rand.fold_in(reset, 5)
    _, (resets, windows, keys, noise) = jax.lax.scan(body, (key, pool), None, length=LAST)
    initial = draw(pool, reset)
    return (
        jax.tree.map(lambda x, y: jnp.concatenate((x[None], y)), initial, resets),
        windows,
        keys,
        noise,
    )


def verify_rng(tape, cfg, variants):
    if (
        cfg.sampler.env_reset_every != 1
        or cfg.sampler.start != "continue"
        or cfg.learner.collector.replay_steps
        or cfg.wm.mode != "off"
        or cfg.run.seed != 92
    ):
        raise ValueError("Expected the original uninterrupted native h4 sampler")
    resets, windows, keys, noise = jax.device_get(
        jax.jit(stream, static_argnums=1)(cfg.run.seed, variants)
    )
    np.testing.assert_array_equal(keys, tape["key"])
    raw = tape["a_pi"] + cfg.learner.window.act_noise * noise
    recorded = tape["term_raw"][..., None]
    np.testing.assert_allclose(raw, recorded, atol=2e-6, rtol=0)
    np.testing.assert_allclose(
        np.clip((recorded[..., 0] + 1) * 0.5, 0, 1), tape["term_applied"], atol=1e-7, rtol=0
    )
    expected = resets[0][0]
    age = np.zeros(N, int)
    for i in range(LAST):
        for t in range(H):
            np.testing.assert_array_equal(expected, tape["index"][i, t])
            np.testing.assert_array_equal(age, tape["term_age"][i, t])
            done = tape["done"][i, t]
            expected = np.where(done, resets[0][i + 1], expected)
            age = np.where(done, 0, age + 1)
    return (
        resets,
        windows,
        {
            "keys": len(keys),
            "decisions": int(recorded.size),
            "resets": int((tape["term_age"] == 0).sum()),
            "max_abs_raw": float(np.max(np.abs(raw - recorded))),
        },
    )


def snapshots(env, tape, resets):
    """Recreate q, v, warm start and accumulated score from recorded controls.

    Only each lane's most recent episode affects its initial state. Replay
    subsequent windows with logged controls and logged reset timing to avoid
    propagating a small policy difference into later counterfactuals.
    """
    start = (FIRST - 1) * H
    ages = tape["term_age"][FIRST - 1, 0]
    original = start - ages
    pool = (original + H - 1) // H
    selected = tuple(jnp.asarray(v[pool, np.arange(N)]) for v in resets)

    def reset(indices, keys):
        return jax.vmap(env.reset)(keys, indices)

    initial = reset(*selected)
    restart = jax.vmap(reset)(*(jnp.asarray(v[FIRST : LAST + 1]) for v in resets))
    begin = int(original.min())
    controls = jnp.asarray(tape["term_raw"].reshape(-1, N, 1)[begin:])
    done = jnp.asarray(tape["done"].reshape(-1, N)[begin:])

    def tick(s, input_):
        time, action, finished = input_
        step = env.batch_step(s, action)
        idx = jnp.maximum(0, (time - start) // H)
        new = jax.tree.map(lambda a: a[idx], restart)
        after = tree_where(finished, new, step)
        return tree_where(time >= original, after, s), s

    # Before 'start' there is no reset between a lane's last reset and its start.
    @jax.jit
    def collect(s, actions, ends):
        _, before = jax.lax.scan(tick, s, (jnp.arange(begin, LAST * H), actions, ends))
        return jax.tree.map(lambda a: a[start - begin :: H], before)

    return collect(initial, controls, done), restart


def batch_window(env, cfg, spec, backward):
    """Use the trainer's exact argument order, clipping, remat and loss sign."""
    c = cfg.critic
    net = critic.make(cfg.actor.precision, c.activation, c.norm)

    def value(args, x):
        params, include = args
        return jnp.where(include, net(params, x), 0.0)

    window = make_window(
        env,
        cfg.window,
        cfg.gamma,
        actor.make(spec),
        value,
        record_pre=True,
        record_obs=True,
        eps=c.norm_eps,
    )
    objective = jax.value_and_grad(window, argnums=(8, 7), has_aux=True) if backward else window

    @jax.jit
    def call(params, state, reset, key, include):
        a, v, norm = params
        result = objective(
            a,
            (v, include),
            norm,
            state,
            reset,
            key,
            env.tables(),
            jnp.zeros(2),
            jnp.zeros((H, N, 1)),
        )
        if backward:
            (loss, (_, log)), (grad, _) = result
        else:
            loss, (_, log) = result
        tape = {k: log[k] for k in ("r", "done", "term", "v2", "cobs_pre", "cobs", "a_pi", "index")}
        tape.update(hist=log["hist"].astype(jnp.float32))
        tape.update({"term_" + k: v for k, v in log["terms"].items()})
        if backward:
            tape["grad_a"] = grad
        return loss, tape

    return call


def verify_batch(actual, reference):
    """Report unrounded errors and exact agreement, including a signed gradient check."""
    errors = {}
    counts = {}
    for k, new in actual.items():
        src = reference[k]
        if src.shape != new.shape or not np.isfinite(new).all():
            raise ValueError(f"invalid shape or nonfinite value for {k}")
        counts[k] = int(np.sum(src != new))
        errors[k] = float(np.max(np.abs(src.astype(np.float64) - new.astype(np.float64))))
    result = {"max_abs": errors, "different": counts}
    if "grad_a" in actual:
        g = actual["grad_a"].ravel()
        f = reference["grad_a"].ravel()
        result["grad_a_relative_l2"] = float(np.linalg.norm(g - f) / max(1e-30, np.linalg.norm(f)))
        result["grad_a_signed_dot"] = float(np.dot(g, f))
        result["grad_a_sign_changes"] = int(np.sum(np.sign(g) != np.sign(f)))
    return result


def run(path, out, cuda):
    jax_setup()
    cfg = config(path)
    folder = Path(cfg.task.fixtures)
    model, scene, reset = load_case(folder)
    variants = load_variants(folder, sha(folder / "h4.xml"))
    tape = read_tape(path)
    resets, windows, checked = verify_rng(tape, cfg, len(variants.q))
    if cuda:
        from nablaengine import jax_ffi

        engine = Engine(model, scene, reset)
        jax_ffi.read_diagnostics(reset=True)
    else:
        if jax.default_backend() != "cpu":
            raise ValueError("preflight requires a CPU worker")
        engine = CPU(model, scene, reset)
        variants = traced(variants)
    env = ThrustControl(engine, variants)
    env.record_decisions = True
    spec = actor_spec_for(env, cfg, "mlp")
    starts, restarts = snapshots(env, tape, resets)
    probe = batch_window(env, cfg.learner, spec, cuda)
    summary = {
        "backend": "nabla_cuda" if cuda else "mujoco_cpu",
        "rng": checked,
        "windows_sha256": sha(path / "windows.npz"),
        "rows": [],
    }
    batches = []
    for i, u in enumerate(UPDATES):
        checkpoint = path / f"ckpt/full_{u - 1:06d}.npz"
        params = restore(checkpoint, spec, cfg.learner)
        args = (
            params,
            jax.tree.map(itemgetter(i), starts),
            jax.tree.map(itemgetter(i), restarts),
            windows[u - 1],
        )
        loss, recorded = jax.device_get(probe(*args, True))
        reference = {k: v[u - 1] for k, v in tape.items()}
        metrics = verify_batch(recorded, reference)
        metrics.update(update=u, checkpoint_sha256=sha(checkpoint), full_loss=float(loss))
        batches_row = {"key": reference["key"], "hist": recorded["hist"], "a_pi": recorded["a_pi"]}
        if cuda:
            reward_loss, reward = jax.device_get(probe(*args, False))
            for field in recorded.keys() - {"v2", "grad_a"}:
                np.testing.assert_array_equal(recorded[field], reward[field])
            if np.any(reward["v2"]) or not np.isfinite(reward["grad_a"]).all():
                raise ValueError("invalid critic-zero pass")
            metrics.update(
                reward_loss=float(reward_loss),
                changed_with_zero=int(np.sum(recorded["grad_a"] != reward["grad_a"])),
            )
            batches_row.update(grad_a=recorded["grad_a"], grad_reward=reward["grad_a"])
        batches.append(batches_row)
        summary["rows"].append(metrics)
        print(u, metrics["max_abs"]["cobs"], metrics["max_abs"].get("grad_a"), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    if cuda:
        summary["diagnostics"] = jax_ffi.read_diagnostics(reset=True)
    arrays = {k: np.stack([row[k] for row in batches]) for k in batches[0]}
    np.savez_compressed(out / "batch.npz", update=np.asarray(UPDATES), **arrays)
    summary["batch_sha256"] = sha(out / "batch.npz")
    summary["bitwise"] = all(not any(r["different"].values()) for r in summary["rows"])
    write(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    device = parser.add_mutually_exclusive_group(required=True)
    device.add_argument("--cpu", action="store_true")
    device.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    run(args.run, args.out, args.cuda)
