"""Read-only tape audit and one-window critic optimizer replay for native H4."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core import checkpoint, critic
from nablapo.core.optim.adam import adam
from nablapo.core.schedules import critic_floor, lr_schedule
from nablapo.core.trainer import jax_setup
from nablapo.nets import critic as net

from playgrad.files import read, sha, write
from reference.h4_critic import weights
from scripts.h4_critic_eval import numpy_net


def td(r, term, done, v2, gamma=0.99, lam=0.95):
    """Independent backward recursion, never crossing an episode or window boundary."""
    r, v2 = r.astype(float), v2.astype(float)
    target = np.empty_like(r)
    for t in reversed(range(r.shape[1])):
        boot = v2[:, t]
        if t + 1 < r.shape[1]:
            # At termination the entire bootstrap is removed below. On timeout
            # or at the end of this window, stop at V(next) even with lambda=1.
            boot = np.where(done[:, t], boot, boot + lam * (target[:, t + 1] - boot))
        target[:, t] = r[:, t] + np.where(term[:, t], 0.0, gamma * boot)
    return target


def reset_inputs():
    variants = read("fixtures/variants.json")

    def pairs(key):
        x = np.asarray([v["reset"][key] for v in variants], np.float32)
        return x[:, :2] - x[:, 6:8]

    return np.column_stack([pairs("q"), pairs("v")])


def mask_checks(a, resets):
    n, h, b = a["r"].shape

    def flatten(x):
        return a[x].reshape((n * h, b) + a[x].shape[3:])

    event, age = flatten("term_event"), flatten("term_age")
    done, term, idx = flatten("done"), flatten("term"), flatten("index")
    pre, post = flatten("cobs_pre"), flatten("cobs")
    np.testing.assert_array_equal(flatten("term_native"), flatten("r"))
    np.testing.assert_array_equal(term, event != 0)
    np.testing.assert_array_equal(done, term | (age == 255))
    if not np.isin(event, [-1, 0, 1]).all() or np.any((age < 0) | (age >= 256)):
        raise ValueError("invalid hard event or decision age")
    np.testing.assert_array_equal(age[0], 0)
    np.testing.assert_array_equal(age[1:], np.where(done[:-1], 0, age[:-1] + 1))
    live = ~done[:-1]
    np.testing.assert_array_equal(idx[:-1][live], idx[1:][live])
    np.testing.assert_array_equal(pre[1:][live], post[:-1][live])
    if np.any((idx < 0) | (idx >= len(resets))):
        raise ValueError("unknown reset index")
    np.testing.assert_array_equal(pre[age == 0], resets[idx[age == 0]])
    np.testing.assert_array_equal(
        np.asarray(jnp.asarray(pre, jnp.bfloat16), np.float32), flatten("hist")
    )
    # The non-event transition's final position determines its distance.
    # Within a terminating decision the recorded reward can use an earlier
    # substep's distance, absent from this tape.
    delta = np.linalg.norm(pre[..., :2], axis=-1) - np.linalg.norm(
        post[..., :2], axis=-1
    )
    dense = np.where(age == 0, 0, delta * 0.1)
    np.testing.assert_allclose(dense[~term], flatten("r")[~term], atol=1e-6, rtol=0)
    return {
        "decisions": int(done.size),
        "starts": int((age == 0).sum()),
        "continuations": int(live.sum()),
        "goals": int((event == 1).sum()),
        "hazards": int((event == -1).sum()),
        "timeouts": int((done & ~term).sum()),
        "inside_window_timeout": int((a["done"][:, :-1] & ~a["term"][:, :-1]).sum()),
        "inside_window_terminal": int(a["term"][:, :-1].sum()),
        "end_window_live": int((~a["done"][:, -1]).sum()),
        "end_window_terminal": int(a["term"][:, -1].sum()),
        "end_window_timeout": int((a["done"][:, -1] & ~a["term"][:, -1]).sum()),
        "max_live_reward_error": float(np.max(abs(dense[~term] - flatten("r")[~term]))),
    }


def initial(cfg):
    # Upstream trainer.py splits from the run seed before building either network.
    _, _, key = jax.random.split(jax.random.PRNGKey(cfg["run.seed"]), 3)
    layers = net.init(
        key,
        4,
        cfg["learner.critic.hidden"],
        cfg["learner.critic.init"],
        cfg["learner.critic.norm"],
        cfg["learner.critic.out_scale"],
    )
    return jax.device_get((layers, critic.init_norm(4)))


def pooled(norm, x):
    mean, var, count = (np.asarray(z, float) for z in norm)
    x = x.reshape(-1, 4).astype(float)
    old = count / (count + len(x))
    new = 1 - old
    mu = mean * old + x.mean(0) * new
    variance = old * (var + (mean - mu) ** 2) + new * (x.var(0) + (x.mean(0) - mu) ** 2)
    return mu, variance, np.float32(count + len(x))


def errors(pred, ref):
    d = np.asarray(pred, float) - np.asarray(ref, float)
    return {"rmse": float(np.sqrt(np.mean(d * d))), "max_abs": float(np.max(abs(d)))}


def fit(pred, y):
    mse = np.mean((pred - y) ** 2)
    return float(mse), float(1 - mse / (np.var(y) + 1e-12))


def replay_fits(run, a, logs):
    """Recompute each independent critic fit with the saved previous Adam state."""
    from scripts.critic_direction import config

    cfg = config(run)
    l = cfg.learner
    c, op, s = l.critic, l.optim, l.schedule
    if op.mup_scale or c.epochs_late or c.skip_loss:
        raise ValueError("expected native H4 optimizer")
    schedule = lr_schedule(
        s, op.lr if c.lr < 0 else c.lr, c.epochs * c.minibatches, critic_floor(s)
    )
    opt = adam(
        schedule, c.b1, c.b2, op.global_clip if c.grad_clip < 0 else c.grad_clip, 0.0
    )
    value = net.make(l.actor.precision, c.activation, c.norm)
    step = jax.jit(critic.make_fit(c, l.gamma, value, opt))
    layers, norm = initial(read(run / "config.json")["values"])
    state = opt.init(layers)
    key, _, _ = jax.random.split(jax.random.PRNGKey(cfg.run.seed), 3)
    key, _ = jax.random.split(jax.random.fold_in(key, 0))

    def flat(x):
        return np.concatenate(
            [np.asarray(v, float).ravel() for v in jax.tree.leaves(x)]
        )

    rows = []
    for i, log in enumerate(logs):
        key, k1, k2 = jax.random.split(key, 3)
        np.testing.assert_array_equal(a["key"][i], jax.random.fold_in(k1, 2))
        outs = {
            name: a[name][i] for name in ("r", "v2", "done", "term", "cobs", "cobs_pre")
        }
        new, opt_new, loss, _, quality = jax.device_get(
            step(layers, state, norm, outs, k2)
        )
        arrays, meta = checkpoint.read(run / f"ckpt/full_{i + 1:06d}.npz")
        if meta["update"] != i + 1:
            raise ValueError("snapshot mismatch")
        previous = flat(layers)
        layers = checkpoint.restore(arrays, "critic", layers)
        norm = checkpoint.restore(arrays, "cnorm", norm)
        state = checkpoint.restore(arrays, "opt_critic", state)
        target = flat(layers)
        for actual, expected in zip(
            jax.tree.leaves(opt_new), jax.tree.leaves(state), strict=True
        ):
            if np.issubdtype(actual.dtype, np.integer):
                np.testing.assert_array_equal(actual, expected)
        rows.append(
            {
                "params": errors(flat(new), target),
                "actual_delta": errors(previous, target),
                "adam": errors(flat(opt_new), flat(state)),
                "loss_abs": abs(float(loss) - log["critic_loss"]),
                "quality_max": errors(quality, log["critic_fit"])["max_abs"],
            }
        )
    return rows


def audit(run):
    cfg = read(run / "config.json")["values"]
    expected = {
        "learner.critic.lam": 0.95,
        "learner.gamma": 0.99,
        "learner.critic.norm_source": "pre",
        "learner.critic.norm_kind": "count",
        "learner.critic.state": "pre",
        "learner.window.horizon": 8,
        "learner.num_envs": 32,
        "learner.window.truncation_value": "next",
        "learner.collector.replay_steps": 0,
        "learner.actor.precision": "tf32",
    }
    if any(cfg[k] != v for k, v in expected.items()):
        raise ValueError("expected native H4 pre-observation, next-value protocol")
    logs = [json.loads(row) for row in (run / "log.jsonl").read_text().splitlines()]
    with np.load(run / "windows.npz", allow_pickle=False) as tape:
        a = {k: tape[k] for k in tape.files}
    n = cfg["run.updates"]
    if (
        len(logs) != n
        or a["r"].shape != (n, 8, 32)
        or not all(np.isfinite(v).all() for v in a.values())
    ):
        raise ValueError("missing or nonfinite windows")
    counts = mask_checks(a, reset_inputs())
    r, term, done, v2 = (a[k] for k in ("r", "term", "done", "v2"))
    y = td(r, term, done, v2)
    actual = jax.jit(jax.vmap(lambda *x: critic.td_lambda(*x, 0.99, 0.95)))(
        r, term, done, v2
    )
    np.testing.assert_allclose(y, actual, atol=1e-6, rtol=0)
    # Deliberately wrong controls quantify how much the masks matter.
    treat_time_as_terminal = td(r, done, done, v2)
    allow_timeout_leak = td(r, term, term, v2)
    ignore_terminal = td(r, np.zeros_like(term), done, v2)
    replays = replay_fits(run, a, logs)
    norm_stats, norm_count = [], []
    recorded = []
    layers, norm = initial(cfg)
    rows = []
    for i, log in enumerate(logs):
        u = i + 1
        if log["update"] != i or log["task"]["native_update"] != u:
            raise ValueError("mismatched update numbering")
        snapshot = weights(run, u)
        updated, next_norm = snapshot["critic"], snapshot["cnorm"]
        for x, z in zip(snapshot["actor"]["obs_norm"], next_norm[:2], strict=True):
            np.testing.assert_array_equal(x, z)
        pre, post = a["cobs_pre"][i], a["cobs"][i]
        predicted = numpy_net(post, layers, norm)
        before = numpy_net(pre, layers, norm)
        after = numpy_net(pre, updated, norm)
        wrong_norm = numpy_net(post, layers, next_norm)
        wrong_time = numpy_net(post, updated, next_norm)
        expected_norm = pooled(norm, pre)
        np.testing.assert_array_equal(next_norm[2], expected_norm[2])
        norm_error = errors(next_norm[:2], expected_norm[:2])
        norm_stats.append(norm_error["max_abs"])
        norm_count.append(float(next_norm[2]))
        pm, pv = fit(before, y[i])
        qm, qv = fit(after, y[i])
        fit_log = np.array(log["critic_fit"])
        duplicate = np.array([pm, qm, pv, qv])
        recorded.append((predicted, before, wrong_norm, wrong_time))
        rows.append(
            {
                "update": u,
                "replay": replays[i],
                "source": "seed" if i == 0 else f"full_{i:06d}.npz",
                "snapshot": sha(run / f"ckpt/full_{u:06d}.npz"),
                "norm_count": norm_count[-1],
                "norm_max_error": norm_stats[-1],
                "v2": errors(predicted, v2[i]),
                "target_mean": float(y[i].mean()),
                "target_sd": float(y[i].std()),
                "fit_cpu": duplicate.tolist(),
                "fit_logged": fit_log.tolist(),
                "fit_mse_max_error": errors(duplicate[:2], fit_log[:2])["max_abs"],
                "fit_ev_max_error": errors(duplicate[2:], fit_log[2:])["max_abs"],
            }
        )
        layers, norm = updated, next_norm
    predictions = np.asarray(recorded)
    ablations = {
        name: errors(predictions[:, j], v2)
        for j, name in enumerate(
            (
                "next_previous_snapshot",
                "pre_previous_snapshot",
                "next_updated_norm",
                "next_updated_snapshot",
            )
        )
    }
    diff = predictions[:, 0] - v2
    subsets = {
        name: errors(diff[mask], 0) if mask.any() else None
        for name, mask in {
            "goals": a["term_event"] == 1,
            "hazards": a["term_event"] == -1,
            "timeouts": done & ~term,
            "live": ~done,
        }.items()
    }
    return {
        "scope": "H4 read-only native training-window diagnostic",
        "run": str(run),
        "updates": n,
        "source": {
            p: sha(run / p)
            for p in ("windows.npz", "config.json", "config.resolved.toml", "log.jsonl")
        },
        "code": {
            p: sha(p)
            for p in (
                "scripts/h4_critic_wiring.py",
                "scripts/critic_direction.py",
                "upstream/NablaPO/src/nablapo/core/schedules.py",
                "upstream/NablaPO/src/nablapo/core/optim/adam.py",
                "upstream/NablaPO/src/nablapo/nets/critic.py",
                "upstream/NablaPO/src/nablapo/nets/mlp.py",
                "reference/h4_critic.py",
                "scripts/h4_critic_eval.py",
                "fixtures/variants.json",
                "playgrad/gpu_task.py",
                "upstream/NablaPO/src/nablapo/core/trainer.py",
                "upstream/NablaPO/src/nablapo/core/critic.py",
                "upstream/NablaPO/src/nablapo/core/windows.py",
            )
        },
        "masks": counts,
        "replay": {
            "max_weight_error": max(x["params"]["max_abs"] for x in replays),
            "max_adam_error": max(x["adam"]["max_abs"] for x in replays),
            "max_loss_error": max(x["loss_abs"] for x in replays),
            "weight_rmse": float(
                np.sqrt(np.mean([x["params"]["rmse"] ** 2 for x in replays]))
            ),
            "update_rmse": float(
                np.sqrt(np.mean([x["actual_delta"]["rmse"] ** 2 for x in replays]))
            ),
        },
        "normalizer_max_error": max(norm_stats),
        "final_count": norm_count[-1],
        "v2": ablations,
        "v2_subsets": subsets,
        "td": errors(y, actual),
        "td_ablation": {
            "timeout_as_terminal": errors(treat_time_as_terminal, y),
            "leak_through_timeout": errors(allow_timeout_leak, y),
            "keep_terminal_bootstrap": errors(ignore_terminal, y),
        },
        "fit_mse_max_error": max(row["fit_mse_max_error"] for row in rows),
        "fit_ev_max_error": max(row["fit_ev_max_error"] for row in rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    jax_setup()
    result = audit(args.run)
    write(args.out, result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("rows", "code", "source")},
            indent=2,
        )
    )
