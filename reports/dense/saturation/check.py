"""Fixed-batch intervention on one historical NablaPO update per H4 seed."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from nablapo.core import checkpoint, targets
from nablapo.core.trainer import jax_setup
from nablapo.nets import actor

from playgrad.files import sha, write
from scripts.critic_updates import regression
from scripts.h4_dense_audit import Receipt, digest, np_forward, variants

CASES = (("dense-nablapo-93", 34), ("critic-replay-001", 34), ("dense-nablapo-94", 36))
HERE = Path(__file__).resolve().parent


def flat(tree):
    return np.concatenate(
        [np.asarray(x, dtype=float).ravel() for x in jax.tree.leaves(tree)]
    )


def rms(x):
    return float(np.sqrt(np.mean(np.square(np.asarray(x, float)))))


def no_correction(raw, target):
    """Keep the bounded target displacement, subtracting only the step back to the bound."""
    return raw + (target - np.clip(raw, -1.0, 1.0))


def compare(label, u, obs, save=None):
    receipt = Receipt(label)
    folder = receipt.root / "task"
    cfg, spec, opt, pinned = regression(folder)
    t = cfg.targets
    if (t.action_bound, t.windows, t.batch, t.steps, t.lr, t.update_rms_clip) != (
        1.0,
        1,
        256,
        4,
        0.003,
        0.0,
    ):
        raise ValueError("Expected the historical H4 regression")
    template = actor.init(jax.random.PRNGKey(0), spec)
    before, _ = receipt.snapshot("full", u - 1)
    after, _ = receipt.snapshot("full", u)
    old = checkpoint.restore(before, "actor", template)
    actual = checkpoint.restore(after, "actor", template)
    adam = checkpoint.restore(before, "opt_targets", opt.init(template))
    logged = receipt.json("gradients.json")["rows"][u - 1]
    tape = receipt.arrays("windows.npz")
    key = tape["key"][u - 1]
    raw = tape["a_pi"][u - 1]
    hist = tape["hist"][u - 1]
    grad = tape["grad_a"][u - 1]
    if raw.shape != (8, 32, 1) or logged["update"] != u:
        raise ValueError("Mismatched update")
    apply = actor.make(spec)[0]
    exact, loss = pinned(old, adam, grad, hist, raw[..., 0], np.int32(u - 1), key)
    # Retrieve the exact single-window target and weight mask from the pinned
    # builder. Check against GPU snapshots where target buffers were retained.
    update = targets.make_update(
        t,
        8,
        32,
        cfg.window.cot_clip,
        cfg.schedule.decay_steps,
        jnp.ones(1),
        apply,
        opt,
        cfg.schedule.decay_start,
    )

    @jax.jit
    def target_arrays(params, st, g, x, a, k):
        buffer = targets.init_buffer(t, 8, 32, 4, 0, 1, st, jnp.int32(u - 1))
        outs = {
            "hist": x.astype(jnp.bfloat16),
            "goal": jnp.empty((8, 32, 0), jnp.bfloat16),
            "a_pi": a,
        }
        _, buf, _, _ = update(params, buffer, g, outs, k)
        return buf["tgt"][0], buf["w"][0]

    target, weight = jax.device_get(target_arrays(old, adam, grad, hist, raw, key))
    evidence = "upstream reconstruction"
    if "target_buffer/['tgt']" in after:
        saved = after["target_buffer/['tgt']"][0]
        np.testing.assert_allclose(target, saved, atol=1.0e-6, rtol=0)
        np.testing.assert_array_equal(weight, after["target_buffer/['w']"][0])
        target = saved
        evidence = "archived target buffer"
    replacement = no_correction(raw, target)
    np.testing.assert_allclose(
        replacement - raw, target - np.clip(raw, -1.0, 1.0), atol=3e-7, rtol=0
    )

    # Draw precisely the same four 256-example minibatches as targets.make_update.
    def draw(k):
        _, kt, ke = jax.random.split(k, 3)
        return jax.random.randint(kt, (256,), 0, 8), jax.random.randint(
            ke, (256,), 0, 32
        )

    indices = jax.vmap(draw)(jax.random.split(key, 4))

    @jax.jit
    def replay(params, state, y, h, w, order):
        def mini(carry, ids):
            p, s = carry
            x = h[ids].astype(jnp.bfloat16).astype(jnp.float32)

            def objective(q):
                err = apply(q, x, x[:, :0]) - y[ids]
                return jnp.sum(w[ids] * jnp.mean(err**2, -1)) / jnp.maximum(
                    jnp.sum(w[ids]), 1.0
                )

            value, g = jax.value_and_grad(objective)(p)
            change, s = opt.update(g, s, p)
            return (optax.apply_updates(p, change), s), (value, optax.tree.norm(g))

        (p, _), (losses, norms) = jax.lax.scan(mini, (params, state), order)
        return p, losses, norms

    def run(y):
        p, losses, norms = jax.device_get(replay(old, adam, y, hist, weight, indices))
        return p, {
            "loss": float(losses.mean()),
            "losses": losses.tolist(),
            "gradient_l2": norms.tolist(),
        }

    baseline, base_log = run(target)
    changed, change_log = run(replacement)
    pinned_error = float(abs(flat(exact["net"]) - flat(baseline["net"])).max())
    np.testing.assert_allclose(
        flat(exact["net"]), flat(baseline["net"]), atol=2.0e-6, rtol=0.0
    )
    np.testing.assert_allclose(float(loss), base_log["loss"], atol=2.0e-6, rtol=2.0e-6)
    raw0 = np_forward(old, obs).astype(float)

    def output(p, norm):
        a = np_forward({"net": p["net"], "obs_norm": norm}, obs).astype(float)
        return a, np.clip(0.5 * (a + 1.0), 0.0, 1.0)

    initial = output(old, old["obs_norm"])[1]

    def measure(p, norm):
        a, f = output(p, norm)
        return {
            "mean_thrust": float(f.mean()),
            "thrust_delta": float((f - initial).mean()),
            "thrust_rms": rms(f - initial),
            "raw_rms": rms(a - raw0),
            "weight_step_l2": float(np.linalg.norm(flat(p["net"]) - flat(old["net"]))),
        }

    def paired(norm):
        b = output(baseline, norm)[1]
        c = output(changed, norm)[1]
        return {
            "baseline": measure(baseline, norm),
            "remove_bound": measure(changed, norm),
            "between_thrust_rms": rms(b - c),
            "between_thrust_mean": float((b - c).mean()),
        }

    post = actual["obs_norm"]
    if save is not None:
        save(baseline, changed, post)
    delta = flat(baseline["net"]) - flat(actual["net"])
    return {
        "run": label,
        "update": u,
        "key": key.tolist(),
        "order_sha256": digest(indices),
        "inputs": {
            name: receipt.hashes["task/" + name]
            for name in (
                "windows.npz",
                "gradients.json",
                "config.resolved.toml",
                "policy_spec.json",
                f"ckpt/full_{u - 1:06d}.npz",
                f"ckpt/full_{u:06d}.npz",
            )
        },
        "target_source": evidence,
        "saturated": int((abs(raw) > 1).sum()),
        "weighted": int(weight.sum()),
        "live_action_rows": int((grad != 0).sum()),
        "action_gradient_l2": float(np.linalg.norm(grad)),
        "bound_rms": rms(raw - np.clip(raw, -1.0, 1.0)),
        "further_step_rms": rms(target - np.clip(raw, -1.0, 1.0)),
        "baseline_log": base_log,
        "remove_bound_log": change_log,
        "logged_loss": logged["regression_loss"],
        "logged_gradient_l2": logged["regression_gradient_l2"],
        "max_vs_pinned_weight_error": pinned_error,
        "max_vs_archive_weight_error": float(abs(delta).max()),
        "vs_archive_weight_rmse": rms(delta),
        "vs_archive_thrust_rmse": rms(
            output(baseline, post)[1] - output(actual, post)[1]
        ),
        "initial_thrust": float(initial.mean()),
        "archive": measure(actual, post),
        "normalization_only": measure(old, post),
        "fixed_old_norm": paired(old["obs_norm"]),
        "common_post_norm": paired(post),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=HERE / "result.json")
    args = p.parse_args()
    jax_setup()
    obs = variants()[2]
    rows = [compare(run, u, obs) for run, u in CASES]
    write(
        args.out,
        {
            "rows": rows,
            "starts": len(obs),
            "variants": sha("fixtures/variants.json"),
            "script": sha(__file__),
            "targets": sha("upstream/NablaPO/src/nablapo/core/targets.py"),
            "helpers": {
                name: sha(name)
                for name in ("scripts/critic_updates.py", "scripts/h4_dense_audit.py")
            },
        },
    )
