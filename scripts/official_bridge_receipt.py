"""Verify the stock trainer's smoke output and retain its small replayable artifacts."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import jax
import numpy as np
from nablapo.core import checkpoint

from playgrad.files import read, sha, write
from scripts.official_bridge_budget import release
from scripts.official_bridge_task import configs
from scripts.official_nabla import PACKAGE_SHA

OUT = Path("reports/official/bridge/learner")
T = "upstream/NablaPO/src/nablapo/"
B = T + "tasks/bench/"
R = T + "core/trainer.py"
SRC = [
    ("Task registration and CLI", T + "tasks/registry.py", 34, 64),
    ("Original training entry point", T + "cli/train.py", 16, 49),
    ("Official configuration", "upstream/NablaPO/configs/bench/default.toml", 1, 86),
    (
        "Bench task family, MLP, reward, sampler and policy description",
        B + "task.py",
        11,
        48,
    ),
    (
        "Bench controls, straight-through clamp, observations and end tests",
        B + "env.py",
        23,
        105,
    ),
    (
        "Original engine TaskState",
        "upstream/NablaEngine/src/nablaengine/envs/env.py",
        16,
        31,
    ),
    ("Canonical control and processor", "playgrad/official_bridge.py", 60, 171),
    (
        "Bench plant with explicit CPU diagnostic or supplied engine",
        "playgrad/official_bridge_task.py",
        32,
        92,
    ),
    (
        "Native reset clock and timeout, task registration",
        "playgrad/official_bridge_task.py",
        95,
        136,
    ),
    ("Numeric maximum for return metrics", R, 144, 151),
    ("Value clipping is optional", R, 277, 286),
    ("Generic initial age distribution", R, 290, 294),
    ("Live derivatives with respect to action perturbations", R, 350, 375),
    ("Target loss occupies grad_norm", T + "core/targets.py", 122, 149),
    ("Return scale and log fields", R, 718, 735),
    ("Schedule uses decay_steps", T + "core/schedules.py", 7, 29),
    ("Budget controls loop and final saves", R, 601, 613),
    ("Light checkpoint defaults to EMA", R, 540, 565),
    ("Critic and actor share normalized observations", R, 688, 703),
    ("Stop hook after the public log", R, 758, 766),
    ("External stop with original budget", "scripts/official_bridge_budget.py", 14, 54),
    ("Official deterministic evaluation", B + "evaluate.py", 10, 42),
    ("Independent closed-loop replay", "reference/official_bridge_policy.py", 17, 141),
    ("NumPy frozen inference", T + "policy/load.py", 42, 121),
]


def citations():
    spans = []
    for choice, file, first, last in SRC:
        if not 1 <= first <= last <= len(Path(file).read_text().splitlines()):
            raise ValueError((file, first, last))
        spans.append(
            {
                "choice": choice,
                "path": file,
                "first": first,
                "last": last,
                "sha256": sha(file),
            }
        )
    return spans


def verify(full_dir, cli):
    initial, m0 = checkpoint.read(cli / "ckpt/actor_000000.npz")
    original, _ = checkpoint.read(full_dir / "ckpt/actor_000000.npz")
    light, m1 = checkpoint.read(cli / "ckpt/actor_000001.npz")
    path = cli / "ckpt/full_000001.npz"
    full, meta = checkpoint.read(path)
    assert m0["update"] == 0 and m1["update"] == meta["update"] == 1
    assert m1["actor"] == "ema" and meta["env_steps"] == 4096
    assert initial.keys() == original.keys() == light.keys()
    assert all(np.isfinite(v).all() for v in full.values())
    for name in initial:
        np.testing.assert_array_equal(initial[name], original[name])
        np.testing.assert_array_equal(
            light[name], full[name.replace("actor/", "actor_ema/")]
        )

    def delta(after):
        return float(
            np.sqrt(
                sum(
                    np.sum((v - after[k]) ** 2, dtype=np.float64)
                    for k, v in initial.items()
                    if "['net']" in k
                )
            )
        )

    counts = {k: int(v) for k, v in full.items() if k.endswith(".count")}
    for prefix, expected in (
        ("opt_actor/", 0),
        ("opt_targets/", 8),
        ("opt_critic/", 20),
    ):
        assert {v for k, v in counts.items() if k.startswith(prefix)} == {expected}
    for k in range(2):
        np.testing.assert_array_equal(
            full[f"cnorm/[{k}]"], light[f"actor/['obs_norm'][{k}]"]
        )
    assert full["cnorm/[2]"] == 4096
    assert delta(full) > 0 and delta(light) > 0
    return {
        "start_actors_equal": True,
        "light_matches_ema": True,
        "full_sha256": sha(path),
        "normalizer_rows": 4096,
        "optimizer_counts": counts,
        "live_parameter_change_l2": delta(full),
        "ema_parameter_change_l2": delta(light),
        "metadata": meta,
        "trees": checkpoint.names(full),
    }


def compare(first, second):
    a, b = [read(root / "log.jsonl") for root in (first, second)]
    for key in ("wall_s", "update_s"):
        del a[key], b[key]
    assert a == b and a["update"] == 0 and a["env_steps"] == 4096 and a["grad_norm"] > 0
    return sorted(a)


def learner_hash(resolved):
    values = {k: v for k, v in resolved.values.items() if k.startswith("learner.")}
    data = json.dumps(
        values, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()
    return {"fields": len(values), "sha256": hashlib.sha256(data).hexdigest()}


def receipt(full_dir, cli, native, out):
    base, smoke, changes = configs()
    original = release()
    assert learner_hash(original) == learner_hash(base) == learner_hash(smoke)
    assert not (full_dir / "DONE").exists() and (cli / "DONE").read_text() == "1"
    for root, config in ((full_dir, original), (cli, smoke)):
        assert read(root / "config.json")["values"] == json.loads(
            json.dumps(config.values)
        )
    equal = compare(full_dir, cli)
    stats = verify(full_dir, cli)
    native_curve = read(native / "native-curve.json")
    assert [r["update"] for r in native_curve["rows"]] == [0, 1]
    eval_result = read(cli / "eval_bench_nominal.json")["results"]["1"]
    gap = abs(eval_result["return"] - native_curve["rows"][-1]["score"])
    assert gap < 1e-5
    files = {}

    def keep(src, path):
        dest = out / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        files[str(path)] = sha(dest)

    for group, root in (("cli", cli), ("release", full_dir)):
        for name in ("config.resolved.toml", "log.jsonl", "run.jsonl"):
            keep(root / name, Path(group) / name)
    for name in (
        "ckpt/actor_000000.npz",
        "ckpt/actor_000001.npz",
        "policy_spec.json",
        "eval_bench_nominal.json",
    ):
        keep(cli / name, Path("cli") / name)
    for src in native.rglob("*"):
        if src.is_file() and src.name in {
            "native-curve.json",
            "native.npz",
            "native.json",
        }:
            keep(src, Path("native") / src.relative_to(native))
    report = {
        "scope": "one in-sample CPU diagnostic update, no claim of learning or device execution",
        "backend": jax.default_backend(),
        "jax": jax.__version__,
        "package_sha256": PACKAGE_SHA,
        "equal_log_fields": equal,
        "learner": learner_hash(base),
        "cli_overrides": changes,
        "release_overrides": {
            k: v for k, v in changes.items() if k.startswith("task.")
        },
        "absolute_return_difference": gap,
        "checkpoint": stats,
        "files": files,
        "citations": citations(),
    }
    write(out / "audit.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("full_dir", "cli", "native"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--out", type=Path, default=OUT)
    receipt(**vars(cli.parse_args()))
