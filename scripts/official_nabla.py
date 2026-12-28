"""Validate or plan the pinned NablaPO bench CLI. No subprocess or training at import or CLI time."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "upstream/NablaPO"
TASKS = ("cartpole-swingup", "cartpole-swingup_sparse", "cheetah-run")
DMC_FAMILIES = ("hopper-hop", "hopper-stand", "walker-walk", "walker-run", "walker-stand")
BRAX_ASSETS = {
    "brax-halfcheetah": "half_cheetah.xml",
    "brax-hopper": "hopper.xml",
    "brax-walker2d": "walker2d.xml",
}
BRAX_SHA = {
    "half_cheetah.xml": "4f4a2c6568442331d7ea9478da3c5b7a8664772f756339b384d3e74c0eeee344",
    "hopper.xml": "0fe1b2b922b677f60603da4fc8b9165f4ad98f61ce7f836e13e9a53bc690922d",
    "walker2d.xml": "794c119d4a41ca1307b8a2e81be5663241713d9a53c0812bf93cd52df02ac07f",
}
FAMILY_TASKS = (*DMC_FAMILIES, *BRAX_ASSETS)
ALL_TASKS = (*TASKS, *FAMILY_TASKS)
REVISION = "7519cca7154688844a46f1864e962f509298730f"
VERSION = "0.1.1"
CONFIG = "configs/bench/default.toml"
PROTOCOL = "configs/eval/bench_nominal.toml"
DMC = "tools/check_bench_policies.py"
SHA = {
    CONFIG: "3f1543b116709e6fa729fb627b1a7fd67d5b61b9e7fe3f3faeded6b57f337706",
    PROTOCOL: "1fbd0495d0089167c9ddb8dbd2673d7cbbbe614ce07aae45482a536e62aca483",
    DMC: "0374e5f3c7ceba4b45c096b0ed9ed4cdc24858c51a191e0f3c91f1ce521611ca",
}
PACKAGE_SHA = "2df84fca186b7e75bcf0dd10aba19eead3a40703640a06939f509c1bed094497"
UPDATES = 24414
BATCH = 512 * 8
EPISODES, SEED = 10, 12345


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def verify_brax_asset(task):
    """Use the release engine's resource lookup, with or without a full Brax install."""
    import importlib.resources

    asset = BRAX_ASSETS[task]
    xml = importlib.resources.files("brax") / "envs" / "assets" / asset
    require(hashlib.sha256(xml.read_bytes()).hexdigest() == BRAX_SHA[asset], "wrong Brax XML")


def package_check(task):
    """Source installation and noneditable wheel share the same 103 Python modules."""
    import nablapo

    require(task in ALL_TASKS, f"unknown bench task {task}")
    require(nablapo.__version__ == VERSION, "unexpected NablaPO version")
    package = Path(nablapo.__file__).resolve().parent
    entries = "".join(
        f"{f.relative_to(package)} {digest(f)}\n"
        for f in sorted(package.rglob("*.py"))
        if f.relative_to(package).parts[0] not in ("patches", "configs")
    )
    require(
        hashlib.sha256(entries.encode()).hexdigest() == PACKAGE_SHA,
        "NablaPO package sources differ",
    )


def overrides(task):
    return [] if task == "cheetah-run" else [f"task.env={task}"]


def recipe(task, root=ROOT):
    package_check(task)
    from nablapo.config import resolve
    from nablapo.eval.runner import load_protocol

    root = Path(root)
    for source in (CONFIG, PROTOCOL):
        require(digest(root / source) == SHA[source], f"{source} differs from pinned release")
    resolved = resolve(root / CONFIG, overrides(task))
    protocol = load_protocol(resolved.config.eval.protocol)
    require(protocol["sha256"] == SHA[PROTOCOL], "training resolves a different protocol")
    return resolved, protocol


def argv(task, out, root=ROOT):
    """Return the unmodified library command. The caller owns the external 600 s wall limit."""
    recipe(task, root)
    extra = overrides(task)
    return [
        sys.executable,
        "-m",
        "nablapo.cli.train",
        str((Path(root) / CONFIG).resolve()),
        "--out",
        str(Path(out).resolve()),
        *(["--set", *extra] if extra else []),
    ]


def smoke_plan(out, root=ROOT):
    """Official check_train_smoke, Cheetah only. --strict rejects skipped GPU checks."""
    recipe("cheetah-run", root)
    return {
        "cwd": str(Path(root).resolve()),
        "env": {"NABLAPO_VERIFY_CONFIGS": "bench/default.toml", "NABLAPO_VERIFY_UPDATES": "3"},
        "argv": [
            sys.executable,
            "verify/run.py",
            "--strict",
            "--only",
            "gpu_available",
            "train_smoke",
            "--out",
            str(Path(out).resolve()),
        ],
    }


def read(path):
    return json.loads(path.read_text())


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_observations(task, out, cfg):
    """Require intact records and finite metrics. The trainer logs iteration zero *after* update one."""
    (run,) = jsonl(out / "run.jsonl")
    require(run["task"]["env"] == task and run["resume"] is None, "wrong task or resumed run")
    physics = run["task"]["physics"]
    require(physics["backend"] == "engine" and physics["version"] == "1.0.5", "wrong engine")
    n = cfg.run.updates
    require(run["budget"] == {"updates": n, "hours": 0.0}, "wrong budget")
    require(
        (out / "DONE").read_text().strip() == str(n) and not (out / "DIVERGED").exists(),
        "incomplete run",
    )
    logs = jsonl(out / "log.jsonl")
    require([r["update"] for r in logs] == list(range(0, n, cfg.run.log_every)), "log cadence")
    for row in logs:
        require(row["env_steps"] == (row["update"] + 1) * BATCH, "training step count")
        require(
            all(
                math.isfinite(row[k])
                for k in ("actor_loss", "critic_loss", "grad_norm", "rew_mean", "update_s")
            ),
            "nonfinite log",
        )
    return run, logs


def final_actor(task, run):
    """Check last light actor against full EMA, including the shared observation normalizer."""
    import numpy as np
    from nablapo.core import checkpoint

    n = int((run / "DONE").read_text())
    spec = read(run / "policy_spec.json")
    require(
        spec["task"]["env"] == task and spec["provenance"]["library_version"] == VERSION,
        "policy task/version",
    )
    net = spec["network"]
    require(
        net["family"] == "mlp"
        and net["precision"] == "tf32"
        and net["input_norm"]
        and spec["control"]["output"] == "clip",
        "unexpected policy specification",
    )
    light = run / f"ckpt/actor_{n:06}.npz"
    weights, meta = checkpoint.read(light)
    full, state = checkpoint.read(run / f"ckpt/full_{n:06}.npz")
    for m in (meta, state):
        require(
            m["format"] == checkpoint.FORMAT and m["update"] == n and m["env_steps"] == n * BATCH,
            "checkpoint step count",
        )
    require(meta["actor"] == "ema" and state["n_ema"] == n, "expected EMA")
    expected = {
        k.replace("actor_ema/", "actor/", 1): arr
        for k, arr in full.items()
        if k.startswith("actor_ema/")
    }
    require(bool(expected) and weights.keys() == expected.keys(), "incomplete EMA")
    for k, v in weights.items():
        require(np.isfinite(v).all() and np.array_equal(v, expected[k]), f"invalid EMA tensor {k}")
    return spec, weights, meta, digest(light)


def verify_run(task, out, root=ROOT):
    """Validate a completed released generic run, never a shortened or selected checkpoint."""
    expected, protocol = recipe(task, root)
    return verify_records(task, out, expected, protocol)


def verify_records(task, out, expected, protocol):
    """Verify a complete registered task without relaxing the upstream cadence."""
    from nablapo.config import resolve
    from nablapo.core import checkpoint

    out = Path(out)
    cfg = expected.config
    record = read(out / "config.json")
    require(
        record["nablapo"] == VERSION and not record["techniques"], "wrong library or techniques"
    )
    require(
        record["values"] == json.loads(json.dumps(expected.values)), "changed training settings"
    )
    require(
        resolve(out / "config.resolved.toml").values == expected.values, "changed resolved TOML"
    )
    run, logs = check_observations(task, out, cfg)
    n = cfg.run.updates
    lights = sorted((out / "ckpt").glob("actor_*.npz"))
    ids = [*range(0, n, cfg.run.ckpt_every), n]
    require([f.name for f in lights] == [f"actor_{u:06}.npz" for u in ids], "checkpoint cadence")
    for u, path in zip(ids, lights):
        meta = checkpoint.read_meta(path)
        require(
            meta["actor"] == "ema" and meta["update"] == u and meta["env_steps"] == u * BATCH,
            "light metadata",
        )
    _, _, meta, sha = final_actor(task, out)
    ev = read(out / "eval_bench_nominal.json")
    require(ev["protocol"] == protocol and ev["clips"] == [task], "unexpected evaluation protocol")
    results = ev["results"]
    require(
        set(results) == {str(i) for i in [*range(cfg.eval.every, n, cfg.eval.every), n]},
        "evaluation cadence",
    )
    for u, r in results.items():
        require(
            r["update"] == int(u) and r["actor"] == "ema" and r["episodes"] == protocol["envs"],
            "wrong actor or episode count",
        )
        require(
            all(
                math.isfinite(r[k])
                for k in ("return", "return_std", "alive_frac", "wall_s", "seconds")
            ),
            "nonfinite evaluation",
        )
    return {
        "task": task,
        "updates": n,
        "env_steps": meta["env_steps"],
        "actor_sha256": sha,
        "nablapo": VERSION,
        "engine": run["task"]["physics"],
        "seed": cfg.run.seed,
        "logs": len(logs),
        "evaluations": len(results),
        "light_checkpoints": len(lights),
        "config_sha256": digest(out / "config.resolved.toml"),
        "nominal_final": results[str(n)],
    }


def export_actor(task, run, out):
    """Use the serialized BenchTask MLP spec. Upstream cli.export defaults to enc_dec."""
    package_check(task)
    import jax
    import numpy as np
    from nablapo.core import checkpoint
    from nablapo.nets import actor as actor_net
    from nablapo.policy.spec import flat_params

    spec, arrays, meta, sha = final_actor(task, Path(run))
    actor_spec = actor_net.ActorSpec(
        **{**spec["network"], "hidden": tuple(spec["network"]["hidden"])}
    )
    template = actor_net.init(jax.random.PRNGKey(0), actor_spec)
    actor = checkpoint.restore(arrays, "actor", template)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / "policy_spec.json").exists(), "policy already exists")
    with (out / "actor.npz").open("xb") as f:
        np.savez(f, **flat_params(actor))
    spec["provenance"].update(
        update=meta["update"],
        actor="ema",
        weights_sha256=digest(out / "actor.npz"),
        checkpoint_sha256=sha,
    )
    (out / "policy_spec.json").write_text(json.dumps(spec, indent=1) + "\n")
    return out


def original_scorer(task, root=ROOT):
    """Release loops use native registry names. BenchTask records the prefixed engine ID."""
    package_check(task)
    if task in BRAX_ASSETS:
        expected = {"brax": "0.14.2", "mujoco": "4.0.0", "mujoco-mjx": "4.0.0", "jax": "0.12.0.1"}
        name = task.removeprefix("brax-")
        fn = "run_brax"
    else:
        expected = {"dm-control": "1.0.51", "mujoco": "4.0.0"}
        name, fn = task, "run_dmc"
    versions = {p: importlib.metadata.version(p) for p in expected}
    require(versions == expected, "wrong original simulator versions")
    if task in BRAX_ASSETS:
        verify_brax_asset(task)
    evaluator = Path(root) / DMC
    require(digest(evaluator) == SHA[DMC], "canonical evaluator changed")
    return runpy.run_path(str(evaluator))[fn], name, versions


def score_original(task, policy, root=ROOT):
    """Score a verified full EMA via the release's unmodified DMC or Brax MJX loop."""
    evaluate, name, versions = original_scorer(task, root)
    from nablapo.policy import load

    policy = Path(policy)
    spec = read(policy / "policy_spec.json")
    provenance = spec["provenance"]
    require(
        spec["task"]["env"] == task and provenance["library_version"] == VERSION, "wrong policy"
    )
    require(
        provenance["actor"] == "ema" and provenance["update"] == UPDATES,
        "canonical score requires full budget EMA",
    )
    require(provenance["weights_sha256"] == digest(policy / "actor.npz"), "changed weights")
    import numpy as np
    import warnings
    actor = load(policy)
    raw, targets = actor.act, actor.targets
    checks = {"act": 0, "targets": 0}

    def checked(fn, name):
        def call(*args):
            output = fn(*args)
            require(np.isfinite(output).all(), f"nonfinite {name}")
            checks[name] += 1
            return output
        return call

    actor.act = checked(raw, "act")
    actor.targets = checked(targets, "targets")
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("once", RuntimeWarning)
        returns = evaluate(name, actor, EPISODES, SEED)
    require(checks["act"] == checks["targets"] and checks["act"] > 0, "missing decisions")
    require(len(returns) == EPISODES and all(map(math.isfinite, returns)), "incomplete original scores")
    return {
        "task": task,
        "versions": versions,
        "finite_outputs": checks,
        "warnings": sorted({str(w.message) for w in observed if issubclass(w.category, RuntimeWarning)}),
        "provenance": provenance,
        "evaluator_sha256": SHA[DMC],
        "episodes": EPISODES,
        "seed": SEED,
        "returns": list(map(float, returns)),
        "mean_return": float(sum(returns) / EPISODES),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="command")
    for name in ("plan", "smoke-plan", "check", "export", "score"):
        sub = commands.add_parser(name)
        if name != "smoke-plan":
            sub.add_argument("task", choices=ALL_TASKS)
        if name in ("plan", "smoke-plan", "export"):
            sub.add_argument("--out", required=True, type=Path)
        if name in ("check", "export"):
            sub.add_argument("--run", required=True, type=Path)
        if name == "score":
            sub.add_argument("--policy", required=True, type=Path)
    a = parser.parse_args()
    if a.command == "plan":
        result = {"argv": argv(a.task, a.out), "external_limit_s": 600}
    elif a.command == "smoke-plan":
        result = smoke_plan(a.out)
    elif a.command == "score":
        result = score_original(a.task, a.policy)
    else:
        result = verify_run(a.task, a.run)
        if a.command == "export":
            result["policy"] = str(export_actor(a.task, a.run, a.out))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
