"""Receipt, sequence, inference and fixed-state checks for dense H4 snapshots.

Only read training artifacts and training starts. No simulator or evaluation panel.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core import checkpoint
from nablapo.nets import actor

from playgrad.files import read, sha, write

ROOT = Path("reports/modal")
OUT = Path("reports/dense-audit")
METHODS = ("nablapo", "shac", "ppo")
SEEDS = (92, 93, 94)
SPEC = actor.ActorSpec(
    "mlp", 4, 0, 1, hidden=(32, 32), activation="silu", init="he", input_norm=True
)
APPLY = actor.make(SPEC)[0]


def name(method, seed):
    return (
        "critic-replay-001"
        if method == "nablapo" and seed == 92
        else f"dense-{method}-{seed}"
    )


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(a, b, label):
    if not np.array_equal(a, b):
        raise ValueError(f"Mismatch in {label}")


def digest(tree):
    h = hashlib.sha256()
    for x in jax.tree.leaves(tree):
        h.update(np.asarray(x).tobytes())
    return h.hexdigest()


def variants():
    rows = read("fixtures/variants.json")
    q, v = (np.float32([row["reset"][k] for row in rows]) for k in ("q", "v"))
    return q, v, np.column_stack([a[:, :2] - a[:, 6:8] for a in (q, v)])


@jax.jit
def random_stream(seed):
    key, _, _ = jax.random.split(jax.random.PRNGKey(seed), 3)
    key, kr = jax.random.split(jax.random.fold_in(key, 0))

    def pool(k):
        p, r = jax.random.split(k)
        return jax.random.randint(p, (32,), 0, 100), jax.random.split(r, 32)

    def shift(k):
        return (
            jnp.arange(32) + jax.random.randint(jax.random.split(k)[0], (), 0, 32)
        ) % 32

    def advance(k, _):
        nxt, ka, kc = jax.random.split(k, 3)
        draw = jax.random.split(ka)[0]
        return nxt, (
            nxt,
            ka,
            kc,
            jax.random.fold_in(ka, 2),
            *pool(jax.random.fold_in(kc, 11)),
            shift(draw),
        )

    idx, keys = pool(jax.random.fold_in(kr, 5))
    _, (ks, kas, kcs, target, ix, pk, shifts) = jax.lax.scan(
        advance, key, None, length=256
    )

    def prepend(row, rest):
        return jnp.concatenate((row[None], rest))

    return {
        "key": prepend(key, ks),
        "actor": kas,
        "critic": kcs,
        "target": target,
        "pool": prepend(idx, ix),
        "pool_keys": prepend(keys, pk),
        "shift": prepend(shift(kr), shifts),
    }


def np_forward(tree, x):
    m, v = tree["obs_norm"]
    h = np.clip((x - m) / np.sqrt(v + 1.0e-8), -10, 10)
    for i, (w, b) in enumerate(tree["net"]):
        h = h @ w + b
        if i < 2:
            h = h * np.exp(-np.logaddexp(0.0, -h))
    return h[:, 0]


@jax.jit
def upstream(trees, x):
    return jax.vmap(lambda p: APPLY(p, x, x[:, :0])[:, 0])(trees)


def rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, float) ** 2)))


def drift(old, new, obs, before, after):
    # Symmetric split of the interaction between weights and running moments.
    weights = np_forward({"net": new["net"], "obs_norm": old["obs_norm"]}, obs).astype(
        float
    )
    norm = np_forward({"net": old["net"], "obs_norm": new["obs_norm"]}, obs).astype(
        float
    )
    before, after = before.astype(float), after.astype(float)
    delta = after - before
    w = 0.5 * ((weights - before) + (after - norm))
    n = delta - w

    def thrust(raw):
        return (np.clip(raw, -1, 1) + 1) / 2

    t = thrust(after) - thrust(before)
    return {
        "raw_mean": float(after.mean()),
        "thrust_mean": float(thrust(after).mean()),
        "raw_rms": rms(delta),
        "weight_rms": rms(w),
        "normalization_rms": rms(n),
        "raw_delta": float(delta.mean()),
        "weight_delta": float(w.mean()),
        "normalization_delta": float(n.mean()),
        "thrust_rms": rms(t),
        "thrust_max": float(abs(t).max()),
        "saturated": int((abs(after) >= 1).sum()),
        "parameter_delta_l2": float(
            np.sqrt(
                sum(
                    np.sum((x.astype(float) - y) ** 2)
                    for x, y in zip(
                        jax.tree.leaves(new["net"]),
                        jax.tree.leaves(old["net"]),
                        strict=True,
                    )
                )
            )
        ),
    }


class Receipt:
    def __init__(self, slug):
        self.root = ROOT / slug
        self.hashes = read(self.root / "receipt.json")["hashes"]
        self.seen = set()

    def data(self, file):
        key = "task/" + file
        buf = (self.root / key).read_bytes()
        require(
            hashlib.sha256(buf).hexdigest() == self.hashes[key],
            f"receipt mismatch {file}",
        )
        self.seen.add(key)
        return buf

    def json(self, file):
        return json.loads(self.data(file))

    def arrays(self, file):
        with np.load(io.BytesIO(self.data(file)), allow_pickle=False) as z:
            result = dict(z)
        require(all(np.isfinite(x).all() for x in result.values()), f"nonfinite {file}")
        return result

    def snapshot(self, kind, u):
        data = self.arrays(f"ckpt/{kind}_{u:06d}.npz")
        meta = json.loads(data.pop("__meta__").tobytes())
        require(
            meta["format"] == "nablapo.ckpt/1" and meta["update"] == u, f"metadata {u}"
        )
        return data, meta


def count_check(z, u, method):
    expected = (
        {"optimizer": 16 * u}
        if method == "ppo"
        else {
            "opt_critic": 4 * u,
            "opt_actor": u if method == "shac" else 0,
            **({"opt_targets": 4 * u} if method == "nablapo" else {}),
        }
    )
    for prefix, count in expected.items():
        keys = [k for k in z if k.startswith(prefix + "/") and k.endswith(".count")]
        require(
            len(keys) == (1 if method == "ppo" else 2), f"optimizer leaves {prefix}"
        )
        for key in keys:
            check(z[key], count, key)
    if method == "ppo":
        for k, v in z.items():
            if k.startswith("actor/['net']"):
                check(v, z[k.replace("actor/", "params/")], k)
        check(z["params/['log_sigma']"], np.float32([np.log(0.09)]), "fixed log sigma")
    else:
        check(z["sampler/['none']"], 0, "unused sampler")
    norm = "norm" if method == "ppo" else "cnorm"
    for i in range(2):
        check(z[f"actor/['obs_norm'][{i}]"], z[f"{norm}/[{i}]"], "normalizer copy")
    count = np.float32(1e-4)
    for _ in range(u):
        count += np.float32(256)
    check(z[norm + "/[2]"], count, "running count")


def rollout_check(z, u, stream, variants, ppo):
    q, v, _ = variants
    prefix = "pool/" if ppo else "probs/"
    pool = stream["pool"][u]
    check(z["key/"], stream["key"][u], "training RNG")
    check(z[prefix + ".index"], pool, "reset index")
    check(z[prefix + ".key"], stream["pool_keys"][u], "reset RNG")
    check(z[prefix + ".scene.q"], q[pool], "reset poses")
    check(z[prefix + ".scene.v"], v[pool], "reset velocities")
    check(z[prefix + ".scene.step"], np.zeros(32), "reset age")
    age = z["state/.ep"]
    check(age, z["state/.scene.step"], "live age")
    require((age >= 0).all() and (age < 256).all(), "age bounds")
    check(z["state/.scene.event"], np.zeros(32), "unreset terminal")
    check(
        z["state/.residual"],
        np.column_stack(
            [a[:, :2] - a[:, 6:8] for a in (z["state/.scene.q"], z["state/.scene.v"])]
        ),
        "live actor inputs",
    )
    # At the end of window u a new episode of age 0..7 last reset during
    # precisely this window. Before window one the original rotated pool applies.
    last = u - (age // 8)
    require((last >= 0).all(), "age predates training")
    origin = np.maximum(last - 1, 0)
    shift = stream["shift"][last, np.arange(32)]
    check(z["state/.index"], stream["pool"][origin, shift], "live variant provenance")
    check(z["state/.key"], stream["pool_keys"][origin, shift], "live row RNG")


def logs_for(receipt, method):
    if method == "ppo":
        return receipt.json("metrics.json")
    return [json.loads(line) for line in receipt.data("log.jsonl").splitlines()]


def tape_for(receipt, method, stream):
    if method == "ppo":
        return {}, []
    tape = receipt.arrays("windows.npz")
    check(tape["r"].shape, (256, 8, 32), "window dimensions")
    check(tape["term"], tape["term_event"] != 0, "event mask")
    check(tape["done"], tape["term"] | (tape["term_age"] == 255), "timeout mask")
    if method == "shac":
        check(tape["actor_key"], stream["actor"], "SHAC actor key")
        check(tape["critic_key"], stream["critic"], "critic key")
        return tape, []
    check(tape["key"], stream["target"], "target key")
    grads = receipt.json("gradients.json")["rows"]
    check([x["update"] for x in grads], np.arange(1, 257), "gradient timeline")
    np.testing.assert_allclose(
        np.linalg.norm(tape["grad_a"].reshape(256, -1), axis=1),
        [x["action_gradient_l2"] for x in grads],
        rtol=2.0e-6,
        atol=1.0e-10,
    )
    return tape, grads


def target_stats(tape, i, cfg, full=None):
    """Rebuild single-DOF action targets and distinguish bound correction from the proposed movement."""
    data = {
        "live_rows": None,
        "saturated_rows": None,
        "saturated_zero_grad": None,
        "raw_bound_rms": None,
        "clipped_step_rms": None,
        "target_max_error": None,
    }
    if not cfg.get("learner.targets.enabled"):
        return data
    raw = tape["a_pi"][i, ..., 0].astype(float)
    g = -tape["grad_a"][i, ..., 0].astype(float)
    bounds = cfg["learner.targets.action_bound"]
    action = np.clip(raw, -bounds, bounds)
    saturated = abs(raw) > bounds
    live = abs(g) > 0
    if live.any():
        limit = cfg["learner.targets.clip"] * np.median(abs(g[live]))
        g = np.clip(g, -limit, limit)
    floor = cfg["learner.targets.step_floor"]
    scale = cfg["learner.targets.step_rms"] * (
        floor
        + (1.0 - floor)
        * 0.5
        * (1 + np.cos(np.pi * i / cfg["learner.schedule.decay_steps"]))
    )
    eta = scale / np.sqrt((g**2).sum() / max(1, live.sum()) + 1e-30)
    target = np.clip(action + eta * g, -bounds, bounds)
    if full is not None:
        check(
            full["target_buffer/['w']"][0],
            live | saturated,
            "live and saturated regression rows",
        )
        saved = full["target_buffer/['tgt']"][0, ..., 0]
        data["target_max_error"] = float(abs(saved - target).max())
        np.testing.assert_allclose(saved, target, atol=1e-6, rtol=0)
    data.update(
        live_rows=int(live.sum()),
        saturated_rows=int(saturated.sum()),
        saturated_zero_grad=int((saturated & ~live).sum()),
        raw_bound_rms=rms(raw - action),
        clipped_step_rms=rms(target - action),
    )
    return data


def grad_info(method, i, row, grads):
    result = {
        "action_l2": None,
        "actor_gradient_l2": None,
        "regression_loss": None,
        **{f"regression_l2_{j}": None for j in range(1, 5)},
    }
    if method == "nablapo":
        g = grads[i]
        check(g["regression_loss"], row["grad_norm"], "regression log semantics")
        result.update(
            action_l2=g["action_gradient_l2"], regression_loss=g["regression_loss"]
        )
        check(len(g["regression_gradient_l2"]), 4, "target steps")
        result.update(
            {
                f"regression_l2_{j + 1}": x
                for j, x in enumerate(g["regression_gradient_l2"])
            }
        )
    else:
        result["actor_gradient_l2"] = row[
            "actor_grad_norm" if method == "ppo" else "grad_norm"
        ]
    require(
        all(np.isfinite(x) and x >= 0 for x in result.values() if x is not None),
        "invalid gradient",
    )
    return result


def pilot_check(method, trees, obs, trial, final, logs):
    old = Receipt(f"native-{method}-001")
    prev = old.json("trial.json")
    require(
        prev["seed"] == trial["seed"] == 92 and prev["decisions"] == trial["decisions"],
        "pilot mismatch",
    )
    check(prev["first_starts"], trial["first_starts"], "initial starts")
    rows = []
    for u in range(0, 257, 32):
        z, _meta = old.snapshot("actor", u)
        profile = checkpoint.restore(z, "actor", trees[u])
        x = np_forward(profile, obs)
        y = np_forward(trees[u], obs)
        rows.append(
            {
                "update": u,
                "actor_equal": digest(profile) == digest(trees[u]),
                "raw_max": float(abs(x - y).max()),
                "thrust_rms": rms((np.clip(x, -1, 1) - np.clip(y, -1, 1)) * 0.5),
            }
        )
    pilot, _ = old.snapshot("full", 256)
    require(set(pilot) <= set(final), "missing pilot leaves")
    require(rows[0]["actor_equal"], "pilot initial actor mismatch")
    diff = [k for k in pilot if not np.array_equal(pilot[k], final[k])]
    previous = logs_for(old, method)
    keys = (
        ("actor_grad_norm", "actor_change", "reward", "success")
        if method == "ppo"
        else ("actor_loss", "grad_norm", "critic_loss", "rew_mean", "term_rate")
    )
    earliest = {
        k: next(
            (
                i + 1
                for i, (x, y) in enumerate(zip(previous, logs, strict=True))
                if x[k] != y[k]
            ),
            None,
        )
        for k in keys
    }
    return {
        "source": old.root.name,
        "receipt": sha(old.root / "receipt.json"),
        "light_pairs": rows,
        "earliest_log_difference": earliest,
        "final_leaves": len(pilot),
        "unequal_final_leaves": len(diff),
        "unequal_groups": sorted({k.split("/")[0] for k in diff}),
        "pilot_starts": prev["episodes_started"],
        "rerun_starts": trial["episodes_started"],
    }


def audit(label, seed, stream, table):
    method = "nablapo" if label == "lr" else label
    rec = Receipt(name(label, seed))
    legacy = rec.root.name == "critic-replay-001"
    trial = rec.json("trial.json")
    require(
        (trial["seed"], trial["decisions"], trial["method"]) == (seed, 65536, method),
        "trial identity",
    )
    cfg = rec.json("config.json")["values"]
    if method == "nablapo":
        require(
            cfg["learner.targets.lr"] == (0.0006 if label == "lr" else 0.003),
            "target step rate",
        )
    spec = rec.json("policy_spec.json")["network"]
    require(
        actor.ActorSpec(**{**spec, "hidden": tuple(spec["hidden"])}) == SPEC,
        "actor spec",
    )
    tape, gradients = tape_for(rec, method, stream)
    ppo = method == "ppo"
    logs = logs_for(rec, method)
    check(len(logs), 256, "logs")
    full = set(range(1 if legacy else 0, 257))
    light = set(range(0, 257, 32 if ppo or legacy else 1))
    expected = {
        f"task/ckpt/{kind}_{u:06d}.npz"
        for kind, ids in (("actor", light), ("full", full))
        for u in ids
    }
    require(
        expected == {k for k in rec.hashes if k.startswith("task/ckpt/")},
        "incomplete coverage",
    )
    require(
        {p.name for p in (rec.root / "task/ckpt").glob("*.npz")}
        == {Path(k).name for k in expected},
        "files mismatch",
    )
    if not legacy:
        dense = rec.json("dense.json")
        require(
            dense["files"]
            == {Path(k).name: rec.hashes[k] for k in expected if "/full_" in k},
            "full manifest",
        )
        if not ppo:
            history = rec.json("history.json")
            require(
                history["windows"] == rec.hashes["task/windows.npz"]
                and len(history["rows"]) == 257,
                "history",
            )
            for u, e in enumerate(history["rows"]):
                require(
                    e["update"] == u
                    and e["env_steps"] == 256 * u
                    and all(
                        e[k] == rec.hashes[f"task/ckpt/{k}_{u:06d}.npz"]
                        for k in ("actor", "full")
                    ),
                    "history mismatch",
                )
    sample = actor.init(jax.random.PRNGKey(0), SPEC)
    trees = []
    starts = 0
    target_metrics = []
    initial_critic = None
    for u in range(257):
        if u in full:
            z, meta = rec.snapshot("full", u)
            check(meta["env_steps"], 256 * u, "full decision count")
            count_check(z, u, method)
            if not legacy:
                rollout_check(z, u, stream, table, ppo)
                if ppo:
                    check(meta["optimizer_steps"], 16 * u, "PPO optimizer counter")
                elif u < 256:
                    check(
                        z["state/.residual"],
                        tape["cobs_pre"][u, 0],
                        "next window continuity",
                    )
                if not ppo and method == "nablapo":
                    check(z["target_buffer/['it']"], u, "buffer update")
                    check(z["target_buffer/['count']"], u, "buffer count")
                    if u:
                        check(
                            z["target_buffer/['hist']"][0],
                            tape["hist"][u - 1],
                            "buffer history",
                        )
                if not u:
                    tag = "params/['critic']" if ppo else "critic/"
                    initial_critic = digest(
                        [z[k] for k in sorted(z) if k.startswith(tag)]
                    )
        if u in light:
            standalone, meta = rec.snapshot("actor", u)
            check(meta["env_steps"], 256 * u, "light decision count")
            if u in full:
                for k, x in standalone.items():
                    check(z[k], x, "light actor")
            else:
                z = standalone
        if u:
            target_metrics.append(target_stats(tape, u - 1, cfg, None if legacy else z))
            row = logs[u - 1]
            require(
                row["update"] == u - int(not ppo) and row["env_steps"] == 256 * u,
                "log clock",
            )
            source = row if ppo else row["task"]
            resets = source["starts"]
            starts += len(resets)
            for t, b, idx in resets:
                previous = u - int(t == 0)
                expected = stream["pool"][
                    max(0, previous - 1), stream["shift"][previous, b]
                ]
                check(idx, expected, "reset draw")
            if tape:
                expected = [
                    [int(t), int(b), int(tape["index"][u - 1, t, b])]
                    for t, b in zip(
                        *np.where(tape["term_age"][u - 1] == 0), strict=True
                    )
                ]
                require(expected == resets, "reset log mismatch")
        trees.append(checkpoint.restore(z, "actor", sample))
    check(starts, trial["episodes_started"], "starts")
    obs = table[2]
    raw = np.stack([np_forward(x, obs) for x in trees])
    direct = np.asarray(upstream(jax.tree.map(lambda *xs: np.stack(xs), *trees), obs))
    error = float(abs(raw - direct).max())
    np.testing.assert_allclose(raw, direct, rtol=5e-6, atol=5e-6)
    rows = []
    for i, row in enumerate(logs):
        change = drift(trees[i], trees[i + 1], obs, raw[i], raw[i + 1])
        if ppo:
            np.testing.assert_allclose(
                change["parameter_delta_l2"], row["actor_change"], rtol=1e-5, atol=1e-7
            )
        rows.append(
            {
                "run": rec.root.name,
                "update": i + 1,
                **change,
                **target_metrics[i],
                **grad_info(method, i, row, gradients),
            }
        )
    k = max(range(256), key=lambda i: rows[i]["thrust_rms"])
    fields = [
        "raw_rms",
        "thrust_rms",
        "parameter_delta_l2",
        "weight_rms",
        "normalization_rms",
        *[k for k, v in target_metrics[0].items() if v is not None],
        *[
            k
            for k, v in grad_info(method, 0, logs[0], gradients).items()
            if v is not None
        ],
    ]
    stats = {
        k: {
            "median": float(np.median([r[k] for r in rows])),
            "max": max(r[k] for r in rows),
            "peak_update": max(rows, key=lambda r, k=k: r[k])["update"],
        }
        for k in fields
    }
    result = {
        "name": rec.root.name,
        "seed": seed,
        "method": label,
        "receipt": sha(rec.root / "receipt.json"),
        "checked_receipt_files": len(rec.seen),
        "lights": len(light),
        "full": len(full),
        "paired": len(full & light),
        "rollout_snapshots": 0 if legacy else len(full),
        "max_raw_error": error,
        "actor_zero": digest(trees[0]),
        "critic_zero": initial_critic,
        "first_starts": digest(np.array(trial["first_starts"])),
        "starts": starts,
        "stats": stats,
        "sharpest": rows[max(0, k - 1) : k + 2],
        "peak": k + 1,
    }
    if method == "nablapo":
        result["bound_only_updates"] = [
            r["update"]
            for r in rows
            if r["raw_bound_rms"] > 0 and r["clipped_step_rms"] == 0.0
        ]
    if seed == 92 and label in METHODS:
        result["pilot"] = pilot_check(method, trees, obs, trial, z, logs)
    print(rec.root.name, error, rows[k]["thrust_rms"], k + 1, flush=True)
    return result, rows


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    table = variants()
    rows = []
    windows = []
    for seed in SEEDS:
        stream = jax.device_get(random_stream(seed))
        cohort = []
        for method in (*METHODS, "lr"):
            result, data = audit(method, seed, stream, table)
            cohort.append(result)
            windows.extend(data)
        for field in ("actor_zero", "critic_zero", "first_starts"):
            require(
                len({r[field] for r in cohort if r[field] is not None}) == 1,
                f"seed {seed} {field}",
            )
        rows.extend(cohort)
    with (out / "windows.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(windows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(windows)
    write(
        out / "audit.json",
        {
            "rows": rows,
            "script": sha(__file__),
            "windows": sha(out / "windows.csv"),
            "inputs": sha("fixtures/variants.json"),
            "starts": len(table[2]),
            "n_full": sum(r["full"] for r in rows),
            "n_light": sum(r["lights"] for r in rows),
            "n_pairs": sum(r["paired"] for r in rows),
            "n_rollout": sum(r["rollout_snapshots"] for r in rows),
            "inference_count": len(table[2]) * len(rows) * 257,
            "jax": jax.__version__,
            "numpy": np.__version__,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=OUT)
    main(p.parse_args().out)
