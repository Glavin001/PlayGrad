"""Score state-value predictions and first-step rankings using independent native returns."""

import argparse
import os
import subprocess
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.files import read, sha, write
from reference import h4_critic as sim

BOOT = 883243
DRAWS = 4000


def numpy_net(obs, layers, norm):
    x = np.asarray(obs, np.float64)
    x = np.clip((x - norm[0]) / np.sqrt(np.asarray(norm[1], float) + sim.EPS), -10, 10)
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i + 1 < len(layers):
            x = x * np.exp(-np.logaddexp(0.0, -x))
    return x[..., 0]


def verify(run, step, data):
    """Load independently through NablaPO's own checkpoint and network API."""
    from nablapo.core import checkpoint
    from nablapo.core.critic import init_norm, normalize
    from nablapo.nets import actor, critic

    raw = sim.weights(run, step)
    arrays, meta = checkpoint.read(run / f"ckpt/full_{step:06d}.npz")
    spec = actor.ActorSpec(**read(run / "policy_spec.json")["network"])
    cfg = read(run / "config.json")["values"]
    key = jax.random.PRNGKey(0)
    actor_p = checkpoint.restore(arrays, "actor", actor.init(key, spec))
    critic_p = checkpoint.restore(
        arrays, "critic", critic.init(key, 4, cfg["learner.critic.hidden"], init="he")
    )
    norm = checkpoint.restore(arrays, "cnorm", init_norm(4))
    for name, tree in (("actor", actor_p), ("critic", critic_p), ("cnorm", norm)):
        for x, y in zip(jax.tree.leaves(raw[name]), jax.tree.leaves(tree), strict=True):
            np.testing.assert_array_equal(x, y)
    check = np.concatenate(
        (
            data["obs"],
            data["mc_last_obs"].reshape(-1, 4),
            data["action_last_obs"].reshape(-1, 4),
        )
    )
    x = jnp.asarray(check)
    normed = normalize(norm, x, cfg["learner.critic.norm_eps"])
    value = np.asarray(
        critic.make(activation=cfg["learner.critic.activation"])(critic_p, normed)
    )
    mean = np.asarray(actor.make(spec)[0](actor_p, x, x[..., :0]))[:, 0]
    cpu = numpy_net(check, raw["critic"], raw["cnorm"])
    pi = numpy_net(check, raw["actor"]["net"], raw["actor"]["obs_norm"])
    native = np.concatenate(
        (
            data["value"],
            data["mc_last_value"].ravel(),
            data["action_last_value"].ravel(),
        )
    )
    errs = {
        "numpy_critic": float(np.max(np.abs(cpu - value))),
        "jax_reconstruction": float(np.max(np.abs(native - value))),
        "numpy_actor": float(np.max(np.abs(pi - mean))),
        "jax_actor": float(np.max(np.abs(data["mean"] - mean[: len(data["mean"])]))),
    }
    if not max(errs.values()) <= 1e-5:
        raise ValueError(f"network reconstruction error {errs}")
    if not all(
        np.array_equal(x, y) for x, y in zip(actor_p["obs_norm"], norm[:2], strict=True)
    ):
        raise ValueError("different actor and critic statistics")
    return {
        "rows": len(check),
        "max_abs": errs,
        "cnorm": [x.tolist() for x in norm],
        "actor_and_critic_norm_equal": True,
        "activation": "silu",
        "epsilon": spec.input_norm_eps,
        "clip": [-10, 10],
        "checkpoint_format": meta["format"],
    }


def samples(path):
    with np.load(path / "continuations.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def check_paths(data):
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("nonfinite input")
    for mode in ("mc", "action"):
        dims = (
            (len(data["age"]), sim.REPEATS)
            if mode == "mc"
            else (len(data["age"]), 3, sim.ACTION_REPEATS)
        )
        a = {
            k.removeprefix(mode + "_"): v
            for k, v in data.items()
            if k.startswith(mode + "_")
        }
        if not a["done"].all() or a["event"].shape != dims:
            raise ValueError("unfinished continuation")
        np.testing.assert_array_equal(
            a["steps"] + data["age"].reshape(-1, *([1] * (len(dims) - 1))),
            a["last_step"],
        )
        if (
            np.any(a["steps"] < 1)
            or np.any(a["last_step"] > sim.HORIZON)
            or not np.isin(a["event"], [-1, 0, 1]).all()
        ):
            raise ValueError("invalid steps or events")
        timeout = a["event"] == 0
        if not (a["last_step"][timeout] == sim.HORIZON).all():
            raise ValueError("early timeout")
        np.testing.assert_array_equal(a["finite"][~timeout], a["bootstrap"][~timeout])
        np.testing.assert_allclose(
            a["bootstrap"],
            a["finite"] + timeout * sim.GAMMA ** a["steps"] * a["last_value"],
            atol=3e-6,
            rtol=0,
        )


def ci(x, clusters):
    """Resample reset gaps with replacement, preserving all ages and trials per gap."""
    unique, ix = np.unique(clusters, return_inverse=True)
    if len(unique) < 2:
        return None
    total = np.bincount(ix, weights=x)
    count = np.bincount(ix)
    sample = np.random.default_rng(BOOT).integers(
        len(unique), size=(DRAWS, len(unique))
    )
    means = total[sample].sum(1) / count[sample].sum(1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def calibration(v, g, clusters):
    """Value prediction against per-state sample means. Positive bias is overprediction."""
    y = g.astype(float).mean(1)
    x = v.astype(float)
    err = x - y
    mse = float(np.square(err).mean())
    se = np.sqrt(g.astype(float).var(1, ddof=1) / g.shape[1])
    mse_ci = ci(np.square(err), clusters)
    corr = float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 0 and np.std(y) > 0 else None
    slope = (
        float(np.mean((x - x.mean()) * (y - y.mean())) / np.var(x))
        if np.var(x) > 0
        else None
    )
    bins = []
    for ix in np.array_split(np.argsort(x), min(len(x), 4)):
        bins.append(
            {
                "states": len(ix),
                "predicted": float(x[ix].mean()),
                "observed": float(y[ix].mean()),
            }
        )
    return {
        "predicted": float(x.mean()),
        "observed": float(y.mean()),
        "bias": float(err.mean()),
        "bias_ci95": ci(err, clusters),
        "mae": float(abs(err).mean()),
        "rmse": float(np.sqrt(mse)),
        "rmse_ci95": None if mse_ci is None else np.sqrt(mse_ci).tolist(),
        "observed_sd": float(y.std()),
        "prediction_sd": float(x.std()),
        "correlation": corr,
        "r2": float(1 - mse / np.var(y)) if np.var(y) > 0 else None,
        "explained_variance": float(1 - np.var(err) / np.var(y))
        if np.var(y) > 0
        else None,
        "calibration_slope": slope,
        "calibration_intercept": float(y.mean() - slope * x.mean())
        if slope is not None
        else None,
        "mean_mc_se": float(se.mean()),
        "quartiles": bins,
    }


def ranking(q, g, clusters):
    """Compare deterministic first-step Q to paired continuation means over three actions."""
    y = g.astype(float).mean(-1)
    take = q.argmax(1)
    best = y.argmax(1)
    regret = y.max(1) - y[np.arange(len(y)), take]
    gaps = []
    hits = []
    decisive = []
    for i, j in combinations(range(3), 2):
        differences = g[:, i].astype(float) - g[:, j]
        delta = differences.mean(1)
        se = differences.std(1, ddof=1) / np.sqrt(g.shape[-1])
        keep = np.abs(delta) > 1e-6
        gaps.extend(np.abs(delta[keep]))
        hits.extend((np.sign(delta[keep]) == np.sign(q[keep, i] - q[keep, j])).tolist())
        decisive.extend((np.abs(delta[keep]) > 2.1315 * se[keep]).tolist())
    d = np.asarray(decisive, bool)
    hits = np.asarray(hits, bool)
    return {
        "best_counts": np.bincount(best, minlength=3).tolist(),
        "predicted_counts": np.bincount(take, minlength=3).tolist(),
        "top_including_ties": float(np.mean(regret <= 1e-6)),
        "mean_regret": float(regret.mean()),
        "regret_ci95": ci(regret, clusters),
        "pairs": len(hits),
        "ties_excluded": 3 * len(y) - len(hits),
        "correct_pairs": int(hits.sum()),
        "resolved_pairs": int(d.sum()),
        "resolved_correct": int(hits[d].sum()),
        "mean_abs_pair_gap": float(np.mean(gaps)) if gaps else None,
    }


def events(e):
    return {
        "goal": int((e == 1).sum()),
        "hazard": int((e == -1).sum()),
        "timeout": int((e == 0).sum()),
    }


def summarize(data):
    check_paths(data)
    groups = {}
    ages = data["age"]
    obsrows = []
    q = data["action_one_step"]
    np.testing.assert_allclose(
        q, np.broadcast_to(q[:, :, :1], q.shape), atol=1e-6, rtol=0
    )
    for key, sel in [
        ("all", ages >= 0),
        *((str(t), ages == t) for t in sim.AGES),
        ("mid", ages > 0),
    ]:
        if not sel.any():
            continue
        index = data["index"][sel]
        group = {
            "states": int(sel.sum()),
            "gaps": len(set(index)),
            "outcomes": events(data["mc_event"][sel]),
            "mean_score": float(data["mc_score"][sel].mean()),
            "probe_outcomes": events(data["action_event"][sel]),
            "first_actions": [
                {
                    "thrust": float(strength),
                    "outcomes": events(data["action_event"][sel, j]),
                    "predicted": float(q[sel, j, 0].astype(float).mean()),
                    "finite": float(data["action_finite"][sel, j].astype(float).mean()),
                    "bootstrap": float(
                        data["action_bootstrap"][sel, j].astype(float).mean()
                    ),
                }
                for j, strength in enumerate(sim.THRUST)
            ],
        }
        for target in ("finite", "bootstrap"):
            group[target] = calibration(
                data["value"][sel], data["mc_" + target][sel], index
            )
            group[target]["ranking"] = ranking(
                q[sel, :, 0], data["action_" + target][sel], index
            )
        groups[key] = group
    for i, age in enumerate(ages):
        row = {
            "age": int(age),
            "gap": float(sim.GAPS[data["index"][i]]),
            "obs": data["obs"][i].tolist(),
            "value": float(data["value"][i]),
            "raw_actor": float(data["mean"][i]),
            "outcomes": events(data["mc_event"][i]),
            "q_one_step": q[i, :, 0].tolist(),
        }
        for target in ("finite", "bootstrap"):
            values = data["mc_" + target][i].astype(float)
            row[target] = {
                "mean": float(values.mean()),
                "mc_se": float(values.std(ddof=1) / np.sqrt(len(values))),
                "action_means": data["action_" + target][i]
                .astype(float)
                .mean(-1)
                .tolist(),
            }
        obsrows.append(row)
    return groups, obsrows


def report(run, out, update):
    meta = read(out / "native.json")
    if meta["update"] != update:
        raise ValueError("different native update")
    data = samples(out)
    checks = verify(run, update, data)
    groups, rows = summarize(data)
    sources = [
        "scripts/h4_critic_eval.py",
        "reference/h4_critic.py",
        "playgrad/gpu_task.py",
        "playgrad/nabla.py",
        "fixtures/variants.json",
        "locks/sources.txt",
        "upstream/Kinetix/kinetix/environment/env.py",
        "upstream/Kinetix/kinetix/levels/s/h4_thrust_aim.json",
    ]
    sources += [
        f"upstream/NablaPO/src/nablapo/{p}.py"
        for p in (
            "nets/mlp",
            "nets/actor",
            "nets/critic",
            "core/windows",
            "core/trainer",
            "core/critic",
        )
    ]
    return {
        "level": sim.LEVEL,
        "scope": "Frozen native development replay only. No model selection or training.",
        "update": update,
        "gamma": sim.GAMMA,
        "noise": sim.NOISE,
        "bootstrap_seed": BOOT,
        "cluster_draws": DRAWS,
        "network_check": checks,
        "groups": groups,
        "rows": rows,
        "sources": {p: sha(p) for p in sources},
        "checkpoint": sha(run / f"ckpt/full_{update:06d}.npz"),
        "config": sha(run / "config.json"),
        "spec": sha(run / "policy_spec.json"),
        "traces": {p: sha(out / p) for p in ("continuations.npz", "native.json")},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--run", type=Path, default=sim.RUN)
    parser.add_argument("--update", type=int, default=256)
    parser.add_argument(
        "--reuse", action="store_true", help="Only score the existing native traces"
    )
    args = parser.parse_args()
    path = args.run / f"ckpt/full_{args.update:06d}.npz"
    if not path.is_file():
        parser.error(
            f"requires full actor, critic and cnorm at {path}. Actor-only exports lack value parameters"
        )
    frozen = sha(path)
    if not args.reuse:
        args.out.mkdir(parents=True, exist_ok=False)
        subprocess.run(
            [
                ".venv-kinetix/bin/python",
                "-m",
                "reference.h4_critic",
                str(args.run),
                str(args.out),
                "--update",
                str(args.update),
            ],
            check=True,
            timeout=510,
            env={
                **os.environ,
                "PYTHONPATH": "/work:/work/upstream/Kinetix",
                "JAX_PLATFORMS": "cpu",
            },
        )
    result = report(args.run, args.out, args.update)
    if result["checkpoint"] != frozen:
        raise ValueError("checkpoint changed during evaluation")
    write(args.out / "evaluation.json", result)
    for label in ("0", "mid", "all"):
        if label in result["groups"]:
            row = result["groups"][label]
            print(
                label,
                row["states"],
                row["outcomes"],
                "finite RMSE",
                row["finite"]["rmse"],
                "bias",
                row["finite"]["bias"],
            )


if __name__ == "__main__":
    main()
