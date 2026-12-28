"""Replay archived Kinetix policies and independent scripts using MJCF boundary rows."""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from playgrad.files import read, sha, write
from scripts import transfer_drift as drift
from scripts.official_nabla import require

JOBS = ("transfer-h4-001", "transfer-wheel-001", "transfer-arm-001")
OUT = Path("reports/official/contact-parity")
FIELDS = (
    "outcome",
    "steps",
    "score",
    "max_observation_error",
    "max_applied_error",
    "max_predecision_pose_error",
    "first_applied_difference",
)


def export(root):
    """Use the original checkpoint bridge in the pinned reference interpreter."""
    import jax2d
    from nablapo.policy import Policy

    from reference import official_bridge_policy as bridge

    def capture(spec, weights):
        write(folder / "policy_spec.json", spec)
        np.savez(folder / "actor.npz", **weights)
        return Policy(spec, weights)

    package = Path(jax2d.__file__).parent
    write(
        root / "sources.json",
        {key: sha(package / key) for key in ("collision.py", "joint.py", "engine.py")},
    )
    for job in JOBS:
        _, run, _, chosen = drift.rows(job)
        for row in chosen:
            folder = root / job / str(row["update"])
            folder.mkdir(parents=True)
            with patch.object(bridge, "Policy", capture):
                bridge.load(run, row["update"])


def summary(rows, mode):
    completed = [r for r in rows if r[mode]["outcome"] != "prefix"]
    return {
        "attempted": len(rows),
        "completed": len(completed),
        "prefixes": [r["update"] for r in rows if r[mode]["outcome"] == "prefix"],
        "goals": sum(r[mode]["outcome"] == "goal" for r in completed),
        "different_outcomes": [
            r["update"] for r in completed if r[mode]["outcome"] != r["original"]["outcome"]
        ],
        "mean_abs_score_error": float(
            np.mean([abs(r["original"]["score"] - r[mode]["score"]) for r in completed])
        )
        if completed
        else None,
        "mean_peak_observation_error": float(
            np.mean([r[mode]["max_observation_error"] for r in rows])
        ),
        "mean_peak_applied_error": float(np.mean([r[mode]["max_applied_error"] for r in rows])),
    }


def independent(level, base):
    """Use the fixed long-panel policy suite without learning from any replay."""
    from scripts.kinetix_matrix_policy import schedules, signature
    from scripts.kinetix_matrix_port import batch

    require(not level.score_pairs, "overlap-only scores require scalar step")
    commands = schedules(level.level_id)
    path = base / (level.level_id + ".json")
    ref = read(path)
    expected = np.array(ref["outcome"])
    require(ref["actions_sha256"] == signature(commands), "reference action mismatch")
    steps, events, history, rewards = batch(level, commands)
    with np.load(path.with_suffix(".npz")) as archive:
        np.testing.assert_array_equal(archive["reward"].sum(axis=1), ref["score"])
        xy = archive["xy"]
    valid = np.arange(commands.shape[1])[None, :] < np.minimum(steps, ref["steps"])[:, None]
    err = np.mean(np.sum((xy - history[..., :2]) ** 2, axis=-1), axis=-1)
    rms = np.sqrt((err * valid).sum(axis=1) / valid.sum(axis=1))
    return {
        "actions": signature(commands),
        "reference": sha(path),
        "trace": sha(path.with_suffix(".npz")),
        "attempts": len(expected),
        "original_goals": int((expected == 1).sum()),
        "goals": int((events == 1).sum()),
        "different_outcomes": np.flatnonzero(events != expected).tolist(),
        "goal_disagreements": np.flatnonzero((events == 1) != (expected == 1)).tolist(),
        "mean_abs_score_error": float(abs(rewards.sum(axis=1) - ref["score"]).mean()),
        "mean_xy_rmse": float(rms.mean()),
        "mean_abs_steps_error": float(abs(steps - ref["steps"]).mean()),
    }


def probe(level, ref, previous, trace):
    """Inspect the first decision (before policy feedback), including the reset contact depth."""
    import mujoco as mj

    d = mj.MjData(level.model)
    d.qpos[:], d.qvel[:] = level.reset()["q"], level.reset()["v"]
    mj.mj_forward(level.model, d)
    impact = []
    for c in d.contact:
        ids = [level.shape_ids[g] for g in c.geom]
        if c.dist > 0 or any(
            level.model.geom(g).name != f"shape{i}" for g, i in zip(c.geom, ids, strict=True)
        ):
            continue
        beta = level.params["baumgarte_coefficient_collision"]
        target = beta * max(0.0, -float(c.dist) - level.params["slop"]) / level.params["dt"]
        impact.append({"ids": ids, "depth": float(-c.dist), "normal_target": target})
    return {
        "contacts_at_reset": impact,
        "moving": list(level.slots),
        "original_velocity": ref["v"][1].tolist(),
        "baseline_velocity": previous["v"][1].tolist(),
        "candidate_velocity": trace["v"][1].tolist(),
        "baseline_obs_error": float(
            abs(previous["observations"][1] - ref["observations"][1]).max()
        ),
        "candidate_obs_error": float(abs(trace["observations"][1] - ref["observations"][1]).max()),
    }


def replay(job, actors, base):
    import jax
    from nablapo.policy import load

    from playgrad.boundary import _build, boundary_model
    from playgrad.engine import check_codegen
    from playgrad.levels import Level
    from playgrad.observations import initial_contacts, make_observer, observe_state

    folder = drift.DEST / job
    audit = read(folder / "drift.json")
    source = Level(audit["task"])
    models = {"baseline": source, "free": boundary_model(source)}
    all_disks = _build(source, include_driven=True)
    if models["free"].xml != all_disks.xml:
        models["all_disks"] = all_disks
    renderer = jax.jit(make_observer(source, "symbolic_flat"))
    mask = initial_contacts(source)

    def observe(state):
        return np.asarray(observe_state(renderer, state, mask))

    results = {}
    for label, level in models.items():
        offline = check_codegen(level.model)
        require(offline["engine"] == "1.0.5", "use the release engine")
        results[label] = {
            "xml": hashlib.sha256(level.xml.encode()).hexdigest(),
            "codegen": offline,
            "independent": independent(level, base),
            "pairs": level.model.npair,
            "shape_ids": level.shape_ids,
        }
    print(job, {k: v["independent"] for k, v in results.items()}, flush=True)
    rows = []
    for saved in audit["checks"]:
        u = saved["update"]
        path = folder / f"{u:06d}.npz"
        require(saved["trace_sha256"] == sha(path), "stale trajectory")
        with np.load(path) as x:
            ref = {k.removeprefix("original_"): x[k] for k in x.files if k.startswith("original_")}
            previous = {k: x["full_closed_" + k] for k in ("observations", "v")}
        actor = load(actors / job / str(u))
        np.testing.assert_array_equal(
            np.stack([drift.predict(actor, o) for o in ref["observations"]]), ref["actions"]
        )
        row = {k: saved[k] for k in ("update", "original")}
        for mode in ("open", "closed"):
            row[f"baseline_{mode}"] = {k: saved[f"full_{mode}"][k] for k in FIELDS}
            for label, level in models.items():
                if label == "baseline":
                    continue
                event, trace = drift.rollout(
                    level, observe, actor, ref["actions"] if mode == "open" else None
                )
                require(all(np.isfinite(a).all() for a in trace.values()), "nonfinite replay")
                metrics = drift.compare(ref, trace, event, audit["active"], None)
                row[f"{label}_{mode}"] = {k: metrics[k] for k in FIELDS}
                if label == "free" and mode == "closed" and len(rows) == 1:
                    diagnosis = probe(level, ref, previous, trace)
                    diagnosis["update"] = u
        rows.append(row)
    for label, model in results.items():
        for mode in ("open", "closed"):
            model[mode] = summary(rows, f"{label}_{mode}")
    print(job, {k: v["closed"] for k, v in results.items()}, flush=True)
    return {
        "task": source.level_id,
        "source": sha(folder / "drift.json"),
        "models": results,
        "checks": rows,
        "first": diagnosis,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--out", type=Path, default=OUT / "audit.json")
    parser.add_argument("--reference", type=Path, default=Path("runs/kinetix-long/original"))
    args = parser.parse_args()
    if args.export:
        export(args.export)
        return
    import jax
    import mujoco
    import nablaengine

    require(
        jax.default_backend() == "cpu" and nablaengine.__version__ == "1.0.5",
        "CPU, benchmark engine only",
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
        results = {job: replay(job, Path(tmp), args.reference) for job in JOBS}
        write(
            args.out,
            {
                "results": results,
                "mujoco": mujoco.__version__,
                "engine": nablaengine.__version__,
                "native": read(Path(tmp) / "sources.json"),
                "boundary_sha256": sha("playgrad/boundary.py"),
                "warnings": sorted(
                    {str(w.message) for w in recorded if issubclass(w.category, RuntimeWarning)}
                ),
            },
        )


if __name__ == "__main__":
    main()
