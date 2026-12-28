"""Paired CPU-only validation for optional revolute anchor gains in the release forest."""

import argparse
import os
import subprocess
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import mujoco
import nablaengine
import numpy as np
from nablapo.policy import load

from playgrad.engine import check_codegen
from playgrad.families import digest
from playgrad.files import read, sha, write
from playgrad.joint_parity import joint_model
from playgrad.levels import Level
from playgrad.observations import initial_contacts, make_observer, observe_state
from scripts import contact_parity as contacts
from scripts import transfer_drift as drift
from scripts.kinetix_matrix_cases import SHORT, short
from scripts.kinetix_matrix_port import batch
from scripts.official_nabla import require

TARGETS = ("position", "velocity")
OUT = Path("reports/official/joints/audit.json")


def short_panel(level, base):
    """Fixed 32 action streams including the two directions of each motor."""
    path = base / (level.level_id + ".npz")
    commands = short(level.level_id)[:SHORT]
    with np.load(path) as data:
        np.testing.assert_array_equal(commands, data["actions"][:SHORT])
        require(data["valid"][:SHORT].all(), "unexpected termination")
        expected = data["body"][:SHORT, :, list(level.slots)]
        touched = data["touched"][:SHORT]
    steps, _, states, _ = batch(level, commands)
    require((steps == commands.shape[1]).all(), "short replay stopped early")
    diff = states - expected
    out = {"trace_sha256": sha(path), "decisions": int(touched.size), "touched": int(touched.sum())}
    for i, key in enumerate(("x", "y", "angle", "vx", "vy", "omega")):
        out[key + "_rms"] = float(np.sqrt(np.mean(diff[..., i] ** 2)))
    out["position_rms"] = float(np.sqrt(np.mean(np.sum(diff[..., :2] ** 2, axis=-1))))
    out["motor_delta"] = []
    for j in level.joints:
        binding = j["motor_binding"]
        a, b = j["a_index"], j["b_index"]

        def omega(x, body):
            return x[:, 0, level.slots[body], 5] if body in level.slots else 0.0

        def delta(x, a=a, b=b, binding=binding):
            u = omega(x, b) - omega(x, a)
            return [float(u[start + binding] - u[0]) for start in (4, 10)]

        out["motor_delta"].append(
            {"binding": binding, "original": delta(expected), "full": delta(states)}
        )
    return out


def replay(job, actors):
    previous = read(contacts.OUT / "audit.json")["results"][job]
    folder = drift.DEST / job
    require(sha(folder / "drift.json") == previous["source"], "archive changed")
    audit = read(folder / "drift.json")
    source = Level(audit["task"])
    models = {"default": source, **{k: joint_model(source, target=k) for k in TARGETS}}
    renderer = jax.jit(make_observer(source, "symbolic_flat"))
    mask = initial_contacts(source)

    def observe(state):
        return np.asarray(observe_state(renderer, state, mask))

    result = {}
    for label, level in models.items():
        fixed = contacts.independent(level, Path("runs/kinetix-long/original"))
        if label == "default":
            require(
                fixed == previous["models"]["baseline"]["independent"], "script baseline changed"
            )
        result[label] = {
            "xml": digest(level.xml),
            "solref": level.model.eq_solref.tolist(),
            "solimp": level.model.eq_solimp.tolist(),
            "codegen": check_codegen(level.model),
            "scripted": fixed,
            "short": short_panel(level, Path("runs/kinetix-matrix/native")),
        }
        print(
            job,
            label,
            "scripted",
            len(fixed["different_outcomes"]),
            fixed["mean_xy_rmse"],
            "short",
            result[label]["short"]["position_rms"],
            flush=True,
        )
    rows = []
    for saved in audit["checks"]:
        update = saved["update"]
        path = folder / f"{update:06d}.npz"
        require(saved["trace_sha256"] == sha(path), "stale trajectory")
        with np.load(path) as data:
            ref = {
                k.removeprefix("original_"): data[k]
                for k in data.files
                if k.startswith("original_")
            }
        actor = load(actors / job / str(update))
        np.testing.assert_array_equal(
            np.stack([drift.predict(actor, o) for o in ref["observations"]]), ref["actions"]
        )
        row = {"update": update, "original": saved["original"]}
        for mode in ("open", "closed"):
            row[f"default_{mode}"] = {k: saved[f"full_{mode}"][k] for k in contacts.FIELDS}
            for label in TARGETS:
                event, trace = drift.rollout(
                    models[label], observe, actor, ref["actions"] if mode == "open" else None
                )
                require(all(np.isfinite(a).all() for a in trace.values()), "nonfinite replay")
                metrics = drift.compare(ref, trace, event, audit["active"], None)
                row[f"{label}_{mode}"] = {k: metrics[k] for k in contacts.FIELDS}
        rows.append(row)
    for label in models:
        for mode in ("open", "closed"):
            summary = contacts.summary(rows, f"{label}_{mode}")
            result[label][mode] = summary
            print(
                job,
                label,
                mode,
                summary["prefixes"],
                summary["different_outcomes"],
                summary["mean_abs_score_error"],
                flush=True,
            )
    # Preserve prefixes and policy regressions without duplicating baseline observations.
    checks = [
        {
            key: {k: v[k] for k in ("outcome", "steps", "score")} if key != "update" else v
            for key, v in r.items()
        }
        for r in rows
    ]
    return {
        "level": source.level_id,
        "drift_sha256": previous["source"],
        "models": result,
        "checks": checks,
    }


def run(out):
    require(
        jax.default_backend() == "cpu" and nablaengine.__version__ == "1.0.5",
        "CPU release engine required",
    )
    with TemporaryDirectory() as tmp, warnings.catch_warnings(record=True) as recorded:
        subprocess.run(
            [".venv-kinetix/bin/python", "-m", "scripts.contact_parity", "--export", tmp],
            env={
                **os.environ,
                "PYTHONPATH": "/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src",
            },
            timeout=90,
            check=True,
        )
        warnings.simplefilter("once", RuntimeWarning)
        results = {
            job: replay(job, Path(tmp)) for job in ("transfer-wheel-001", "transfer-arm-001")
        }
        write(
            out,
            {
                "results": results,
                "mujoco": mujoco.__version__,
                "engine": nablaengine.__version__,
                "native": read(Path(tmp) / "sources.json"),
                "adapter_sha256": sha("playgrad/joint_parity.py"),
                "warnings": sorted(
                    {str(w.message) for w in recorded if issubclass(w.category, RuntimeWarning)}
                ),
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    run(parser.parse_args().out)
