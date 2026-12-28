"""Rebuild the release settings crosswalk and check an archived short run without training."""

from __future__ import annotations

import argparse
import inspect
import json
import re
import tempfile
import tomllib
from collections import Counter
from functools import cache
from pathlib import Path

from scripts import official_nabla as bench

REPO = bench.ROOT.parents[1]
CONTROL = REPO / "reports/modal/h4-control-002/control"
OUT = REPO / "reports/official/nabla"
PAPER = "https://arxiv.org/html/2611.39503v1"
# Transcribed from arXiv 2611.39503v1, Appendix E, Table 26. Data only, never supplied to training.
TABLE_26 = {
    "cartpole-swingup": ([883, 0], [883, 0], 8, 512, 0.10, "blend"),
    "cartpole-swingup_sparse": ([0, None], [675, 139], 32, 1024, 0.40, "pw"),
    "cheetah-run": ([917, 5], [919, 4], 8, 512, 0.20, "pwall"),
}


def line_map():
    table = {}
    prefix = ""
    for i, row in enumerate((bench.ROOT / bench.CONFIG).read_text().splitlines(), 1):
        if row.startswith("["):
            prefix = row.strip("[]") + "."
        elif row and not row.startswith("#"):
            table[prefix + row.partition("=")[0].strip()] = i
    return table


@cache
def dataclass_lines(cls):
    rows, start = inspect.getsourcelines(cls)
    names = {}
    for number, line in enumerate(rows, start):
        if match := re.match(r"^    (\w+):", line):
            name = cls.__module__.replace(".", "/")
            names[match.group(1)] = f"src/{name}.py#L{number}"
    return names


def annotated(res):
    """One authoritative source for each resolved leaf, including unused/defaulted settings."""
    lines = line_map()
    rows = [
        "# Resolved generic settings",
        "",
        "All three tasks share these values except for the explicit task override below. Unused defaults remain visible. Paths point into the pinned NablaPO tree.",
        "",
        "| Setting | Cheetah default | Resolver layer | Source |",
        "|---|---|---|---|",
    ]
    for key, value in sorted(res.values.items()):
        layer = res.layers[key]
        if layer == "config":
            source = f"{bench.CONFIG}#L{lines[key]}"
        else:
            parent = res.config
            *groups, leaf = key.split(".")
            for field in groups:
                parent = getattr(parent, field)
            source = dataclass_lines(type(parent))[leaf]
        rows.append(
            f"| `{key}` | `{json.dumps(value)}` | {layer} | [{source}](../../../upstream/NablaPO/{source}) |"
        )
    rows += [
        "",
        "The TOML also sets `techniques = []`. Cartpole uses only the corresponding command-line override.",
        "",
    ]
    for task in bench.TASKS[:-1]:
        rows.append(f"- `--set task.env={task}`")
    return "\n".join(rows) + "\n"


def released_records(out):
    from nablapo.config import resolve, write_record

    expected, protocol = bench.recipe("cheetah-run")
    bench.require(len(expected.values) == 166 and not expected.techniques, "unexpected schema")
    (out / "settings.md").write_text(annotated(expected))
    records = {}
    for task in bench.TASKS:
        resolved, proto = bench.recipe(task)
        diff = {k: v for k, v in resolved.values.items() if v != expected.values[k]}
        bench.require(
            diff == ({} if task == "cheetah-run" else {"task.env": task}), "non-task override"
        )
        bench.require(protocol == proto, "protocol differs")
        with tempfile.TemporaryDirectory() as d:
            write_record(resolved, Path(d))
            source = Path(d) / "config.resolved.toml"
            bench.require(resolve(source).values == resolved.values, "config serialization drift")
            name = f"{task}.resolved.toml"
            (out / name).write_bytes(source.read_bytes())
            records[task] = {
                "overrides": bench.overrides(task),
                "resolved": name,
                "sha256": bench.digest(source),
                "layers": dict(Counter(resolved.layers.values())),
            }
    return expected, protocol, records


def check_export(control=CONTROL):
    import jax
    import numpy as np
    from nablapo.core import checkpoint
    from nablapo.nets import actor as net
    from nablapo.policy import load

    spec, _, meta, sha = bench.final_actor("cheetah-run", control)
    with tempfile.TemporaryDirectory() as d:
        pol = load(bench.export_actor("cheetah-run", control, Path(d)))
    full, _ = checkpoint.read(control / f"ckpt/full_{meta['update']:06}.npz")
    desc = net.ActorSpec(**spec["network"])
    actor = checkpoint.restore(full, "actor_ema", net.init(jax.random.PRNGKey(0), desc))
    # Fixed synthetic observations exercise the normalizer, hidden layers and action head.
    h = np.random.default_rng(0).standard_normal((256, desc.hist_dim)).astype(np.float32)
    goal = np.empty((len(h), desc.goal_dim), np.float32)
    expected = np.asarray(net.make(desc)[0](actor, h, goal))
    actual = pol.act(h, goal)
    error = float(np.max(np.abs(actual - expected)))
    bench.require(error < 1e-4, "NumPy actor mismatch")
    return {
        "backend": jax.default_backend(),
        "input": "256 synthetic standard-normal vectors",
        "ema_sha256": sha,
        "max_abs_action_error": error,
        "pass": True,
    }


def control_check(expected):
    from nablapo.config import resolve

    archived = resolve(CONTROL / "config.resolved.toml")
    delta = {
        k: {"default": expected.values[k], "archive": v}
        for k, v in archived.values.items()
        if expected.values[k] != v
    }
    bench.require(
        {k: p["archive"] for k, p in delta.items()}
        == {
            "eval.every": 0,
            "run.updates": 32,
            "run.log_every": 4,
            "run.ckpt_every": 16,
            "run.full_ckpt_every": 16,
        },
        "archived control mismatch",
    )
    run, logs = bench.check_observations("cheetah-run", CONTROL, archived.config)
    return {
        "path": str(CONTROL.relative_to(REPO)),
        "device": run["gpu"],
        "physics": run["task"]["physics"],
        "differences": delta,
        "identical": len(expected.values) - len(delta),
        "log_count": len(logs),
        "last_log": logs[-1]["update"],
        "last_update_s": logs[-1]["update_s"],
        "extrapolated_update_time_only_s": logs[-1]["update_s"] * bench.UPDATES,
        "export": check_export(),
    }


def sources():
    from nablapo import data

    manifest = tomllib.loads((bench.ROOT / "configs/MANIFEST.toml").read_text())
    policies = {p["env"]: p for p in data.models()["policy"] if p["task"] == "bench"}
    recorded = bench.read(bench.ROOT / "docs/results/bench/bench_policies_original.json")
    preview, table = {}, {}
    for task in bench.TASKS:
        p = policies[task]
        ev = p["evaluation"]
        bench.require(
            ev["mean_return"] == recorded[p["name"]]["mean_return"], "preview score mismatch"
        )
        bench.require(
            (ev["episodes"], ev["seed"]) == (bench.EPISODES, bench.SEED),
            "unexpected preview protocol",
        )
        preview[task] = {
            k: p[k] for k in ("env_steps", "revision", "actor", "library_version", "evaluation")
        }
        fixed, tuned, h, b, sigma, est = TABLE_26[task]
        table[task] = {
            "fixed_mean_sd": fixed,
            "tuned_mean_sd": tuned,
            "tuned_recipe": {"horizon": h, "envs": b, "sigma": sigma, "estimator": est},
        }
    return {
        "paper_url": PAPER,
        "paper_table_26_manual": table,
        "preview_original_dmc": preview,
        "preview_published": data.policies_published(),
        "bench_provenance": next(
            r["source"] for r in manifest["config"] if r["path"] == "bench/default.toml"
        ),
    }


def generate(out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    expected, protocol, records = released_records(out)
    smoke = bench.read(bench.ROOT / "docs/results/verify/train_smoke_a_gpu.json")
    reference = smoke["checks"]["train_smoke"]["values"]["bench/default.toml"]
    bench.require(reference["ok"] and reference["records"] == 3, "upstream smoke reference")
    cfg = expected.config
    n = cfg.run.updates
    batch = cfg.learner.num_envs * cfg.learner.window.horizon
    bench.require(n == bench.UPDATES and batch == bench.BATCH, "budget changed")
    report = {
        "upstream": {
            "revision": bench.REVISION,
            "version": bench.VERSION,
            "source_sha256": bench.PACKAGE_SHA,
            "files_sha256": bench.SHA,
        },
        "settings": records,
        "nominal": protocol,
        "budget": {
            "updates": n,
            "transitions": n * batch,
            "max_seconds_per_update_inclusive": 600 / n,
            "min_transitions_per_second_inclusive": n * batch / 600,
            "eval_updates": [*range(cfg.eval.every, n, cfg.eval.every), n],
        },
        "archived_control": control_check(expected),
        "upstream_smoke": {
            "provenance": smoke["provenance"],
            "reference": reference,
            "extrapolated_update_time_only_s": reference["update_s"] * n,
        },
        "references": sources(),
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    result = generate(parser.parse_args().out)
    print(json.dumps(result["archived_control"], indent=2))
