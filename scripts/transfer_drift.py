"""Replay deployment checkpoints on the authored start, with isolated original Kinetix as reference."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import warnings
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from playgrad.files import read, sha, write
from scripts.official_nabla import require

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "reports/official/drift"
MODES = ("full_open", "full_closed", "planar_open", "planar_closed")


def rows(job):
    require(re.fullmatch(r"transfer-[a-z0-9-]+", job), "bad job id")
    run = ROOT / "reports/modal" / job / "bench"
    scores = ROOT / "reports/official/results" / job
    comparison = read(scores / "comparison.json")
    task = comparison["task"]
    curve = read(scores / "native-curve.json")
    require(
        task == curve["level"] == read(run / "policy_spec.json")["task"]["env"],
        "different environments",
    )
    require(
        sha(run / "policy_spec.json") == curve["policy"]
        and curve["inference"] == sha(ROOT / "upstream/NablaPO/src/nablapo/policy/load.py"),
        "inference drift",
    )
    nominal = read(run / "eval_bench_nominal.json")["results"]
    chosen = comparison["checkpoints"]
    require(
        [r["update"] for r in chosen]
        == [int(p.stem.split("_")[-1]) for p in sorted((run / "ckpt").glob("actor_*.npz"))],
        "incomplete comparison",
    )
    for row in chosen:
        u = row["update"]
        item = scores / f"{u:06d}"
        ref = read(item / "native.json")
        require(
            row["actor_sha256"] == ref["actor"] == sha(run / f"ckpt/actor_{u:06d}.npz"),
            "actor mismatch",
        )
        require(
            ref["source"] == sha(ROOT / "reference/official_bridge_policy.py")
            and ref["trajectory"] == sha(item / "native.npz"),
            "original replay drift",
        )
        require(
            row["nominal_return"] == nominal.get(str(u), {}).get("return")
            and row["steps"] == ref["steps"]
            and row["outcome"] == ref["event"]
            and row["score"] == ref["score"],
            "curve mismatch",
        )
    return task, run, scores, chosen


def command(box):
    # Keep the evaluator's arithmetic and float32 rounding, even for [-1,1] ranges.
    return -1.0 + (box + 1.0) * 0.5 * 2.0


def native(job, temp):
    """Executed only in .venv-kinetix. Capture the exact parameters passed to the public Policy."""
    import jax
    import jax.numpy as jnp
    from nablapo.policy import Policy

    from reference import official_bridge_policy as ref
    from reference.kinetix_matrix import bodies

    task, run, scores, chosen = rows(job)
    _params, initial, reset, step = ref.simulation(task)
    rigid = jax.jit(bodies)

    def capture(spec, weights):
        write(folder / "policy_spec.json", spec)
        np.savez(folder / "actor.npz", **weights)
        return Policy(spec, weights)

    for row in chosen:
        u = row["update"]
        folder = temp / str(u)
        folder.mkdir()
        with patch.object(ref, "Policy", capture):
            actor = ref.load(run, u)
        with np.load(scores / f"{u:06d}/native.npz") as z:
            obs, state = initial, reset
            motion = [np.asarray(rigid(state.env_state))]
            checks = []
            for i in range(row["steps"]):
                action = command(actor(obs))
                original_obs = np.asarray(obs)
                obs, state, reward, done, info = step(state, jnp.asarray(action))
                checks.append(
                    [
                        np.max(abs(original_obs - z["observations"][i])),
                        np.max(abs(action - z["actions"][i])),
                        abs(float(reward) - z["rewards"][i]),
                    ]
                )
                motion.append(np.asarray(rigid(state.env_state)))
                require(bool(done) == (i == row["steps"] - 1), "original episode length changed")
            require(
                not np.any(checks) and float(info["returned_episode_returns"]) == row["score"],
                "original replay changed",
            )
        np.save(folder / "motion.npy", motion)
        print("original replay exact", task, u, row["steps"], flush=True)


def applied(actions, active):
    return np.clip(actions[:, active], np.where(np.asarray(active) < 4, -1.0, 0.0), 1.0)


def saturation(actions, active):
    a = actions[:, active]
    effect = applied(actions, active)
    return {
        "bounds_hits_all_6": int((np.abs(actions) == 1).sum()),
        "bounds_hits_active": int((np.abs(a) == 1).sum()),
        "applied_lower_hits": int((effect == np.where(np.asarray(active) < 4, -1.0, 0.0)).sum()),
        "applied_upper_hits": int((effect == 1).sum()),
        "negative_thrust_clipped": int((a[:, np.asarray(active) >= 4] < 0).sum()),
        "applied_sum": effect.sum(axis=0).tolist(),
        "active_commands": int(effect.size),
    }


def predict(actor, obs):
    raw = actor.act(obs[None], np.empty((1, 0), np.float32))
    require(np.isfinite(raw).all(), "nonfinite policy")
    return command(actor.targets(raw)[0])


def rollout(level, observe, actor, fixed=None):
    """Open loops stop on the first terminal or the end of the reference tape. No padding."""
    state = level.reset()
    arrays = {
        "q": [state["q"]],
        "v": [state["v"]],
        "actions": [],
        "observations": [],
        "rewards": [],
        "contacts": [],
    }
    limit = level.params["max_timesteps"] if fixed is None else len(fixed)
    for i in range(limit):
        obs = observe(state)
        action = predict(actor, obs) if fixed is None else fixed[i]
        state = level.step(state, action)
        for key in ("q", "v"):
            arrays[key].append(state[key])
        arrays["actions"].append(action)
        arrays["observations"].append(obs)
        arrays["rewards"].append(state["reward"])
        arrays["contacts"].append(len(state["contacts"]))
        if state["terminated"] or state["truncated"]:
            break
    outcome = {1: "goal", -1: "hazard", 0: "timeout" if state["truncated"] else "prefix"}[
        state["event"]
    ]
    require(outcome != "prefix" or fixed is not None, "unfinished closed loop")
    return outcome, {k: np.asarray(v) for k, v in arrays.items()}


def first_nonzero(values):
    ids = np.flatnonzero(values)
    return int(ids[0]) + 1 if ids.size else None


def compare(ref, trajectory, event, active, nominal):
    n = min(len(ref["actions"]), len(trajectory["actions"]))

    def error(key, span):
        return float(np.max(np.abs(ref[key][:span] - trajectory[key][:span])))

    a = applied(ref["actions"][:n], active)
    b = applied(trajectory["actions"][:n], active)
    control = np.max(abs(a - b), axis=1)
    score = float(sum(trajectory["rewards"]))
    return {
        "outcome": event,
        "steps": len(trajectory["actions"]),
        "score": score,
        "common_steps": n,
        "score_minus_nominal": None if event == "prefix" or nominal is None else score - nominal,
        "common_return_delta": float(
            np.sum(trajectory["rewards"][:n]) - np.sum(ref["rewards"][:n])
        ),
        "max_pose_error": error("q", n + 1),
        "max_velocity_error": error("v", n + 1),
        "max_predecision_pose_error": error("q", n),
        "max_observation_error": error("observations", n),
        "max_six_action_error": error("actions", n),
        "max_applied_error": float(control.max()),
        "first_applied_difference": first_nonzero(control),
        "first_contact": first_nonzero(trajectory["contacts"]),
        "saturation": saturation(trajectory["actions"], active),
    }


def summarize(rows):
    out = {}
    for mode in MODES:
        closed = [r for r in rows if r[mode]["outcome"] != "prefix"]
        comparable = [r for r in closed if r["nominal"] is not None]
        out[mode] = {
            "attempted": len(rows),
            "completed": len(closed),
            "outcomes": dict(Counter(r[mode]["outcome"] for r in rows)),
            "event_disagreements": [
                r["update"] for r in closed if r[mode]["outcome"] != r["original"]["outcome"]
            ],
            "prefixes": [r["update"] for r in rows if r[mode]["outcome"] == "prefix"],
            "score_comparisons": len(comparable),
            "mean_abs_nominal_delta": float(
                np.mean([abs(r[mode]["score_minus_nominal"]) for r in comparable])
            )
            if comparable
            else None,
            "mean_abs_original_delta": float(
                np.mean([abs(r[mode]["score"] - r["original"]["score"]) for r in closed])
            )
            if closed
            else None,
        }
    return out


def generate(job, out=DEST):
    task, run, scores, chosen = rows(job)
    dest = out / job
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as d:
        temp = Path(d)
        subprocess.run(
            [
                str(ROOT / ".venv-kinetix/bin/python"),
                "-m",
                "scripts.transfer_drift",
                job,
                "--native-temp",
                d,
            ],
            env={
                **os.environ,
                "PYTHONPATH": "/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src",
            },
            cwd=ROOT,
            timeout=240,
            check=True,
        )
        import jax
        from nablapo.policy import load

        from playgrad.families import inputs
        from playgrad.levels import Level
        from playgrad.observations import initial_contacts, make_observer, observe_state
        from playgrad.planar import PlanarLevel

        require(jax.default_backend() == "cpu", "CPU replay only")
        levels = {"full": Level(task), "planar": PlanarLevel(task)}
        corrected = read(scores / "comparison.json").get("contact_xml")
        if corrected:
            from scripts.boundary_compile import build_model, xml_hash
            levels["full"] = build_model("free")
            require(levels["full"].level_id == task and xml_hash(levels["full"]) == corrected,
                    "Unverified corrected CPU model")
        level = levels["full"]
        active, _ = inputs(level)
        ids = list(level.slots)
        require(active and ids == list(levels["planar"].slots), "incompatible dynamic bodies")
        # The symbolic_flat path ignores contact masks.
        renderer = jax.jit(make_observer(level, "symbolic_flat"))
        mask = initial_contacts(level)

        def observe(state):
            return np.asarray(observe_state(renderer, state, mask))

        result = {
            "job": job,
            "task": task,
            "active": active,
            "moving_ids": ids,
            "complete": (run / "DONE").exists(),
            "checks": [],
        }
        if corrected:
            result["contact_xml"] = corrected
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("once", RuntimeWarning)
            for row in chosen:
                u = row["update"]
                actor = load(temp / str(u))
                tape = scores / f"{u:06d}/native.npz"
                with np.load(tape) as z:
                    ref = dict(z)
                bodies = np.load(temp / str(u) / "motion.npy")[:, ids]
                ref.update(
                    q=bodies[:, :, :3].reshape(len(bodies), -1),
                    v=bodies[:, :, 3:].reshape(len(bodies), -1),
                )
                np.testing.assert_array_equal(
                    np.stack([predict(actor, x) for x in ref["observations"]]), ref["actions"]
                )
                traces = {f"original_{k}": v for k, v in ref.items()}
                data = {
                    "update": u,
                    "actor": row["actor_sha256"],
                    "original_sha256": sha(tape),
                    "nominal": row["nominal_return"],
                    "original": {k: row[k] for k in ("score", "steps", "outcome")},
                    "original_minus_nominal": None
                    if row["nominal_return"] is None
                    else row["score"] - row["nominal_return"],
                    "original_saturation": saturation(ref["actions"], active),
                    "fresh_reference_exact": True,
                }
                same_state = np.stack(
                    [observe({"q": q, "v": v}) for q, v in zip(ref["q"][:-1], ref["v"][:-1])]
                )
                data["max_same_state_observation_error"] = float(
                    np.max(np.abs(same_state - ref["observations"]))
                )
                for kind, sim in levels.items():
                    for mode in ("open", "closed"):
                        label = f"{kind}_{mode}"
                        event, trace = rollout(
                            sim, observe, actor, ref["actions"] if mode == "open" else None
                        )
                        data[label] = compare(ref, trace, event, active, row["nominal_return"])
                        traces.update({f"{label}_{k}": v for k, v in trace.items()})
                path = dest / f"{u:06d}.npz"
                np.savez_compressed(path, **traces)
                data["trace_sha256"] = sha(path)
                result["checks"].append(data)
                print(
                    task,
                    u,
                    [
                        (k, v["outcome"], round(v["score"], 4))
                        for k, v in data.items()
                        if isinstance(v, dict) and "score" in v
                    ],
                    flush=True,
                )
            result["warnings"] = sorted(
                {str(w.message) for w in recorded if issubclass(w.category, RuntimeWarning)}
            )
    result["summary"] = summarize(result["checks"])
    write(dest / "drift.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job")
    parser.add_argument("--out", type=Path, default=DEST)
    parser.add_argument("--native-temp", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.native_temp:
        native(args.job, args.native_temp)
    else:
        generate(args.job, args.out)
