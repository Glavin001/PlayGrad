r"""Compare paired closed-loop feedback to exact original Kinetix replay.

Run from the project root. Use --updates 0 24414 for selected checkpoints only.

    docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T \
      -e PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src \
      dev taskset -c 6-7 .venv-kinetix/bin/python -m scripts.family_contacts <run-id>

Writes runs/family-contacts/<run-id>.json. Existing archives are read only.
Both rollouts use their own observations and actions. Differences can reflect
feedback as well as physics. Any contact in either substep counts once per
decision. The GPU tape has no identities or substep ordering for its contacts.
"""

import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

import numpy as np

from playgrad.files import read, sha, write
from scripts.official_nabla import require

EVENTS = {-1: "hazard", 0: "timeout", 1: "goal"}


def simulation(task):
    """Augment only this instance of the original scorer with a one-bit contact observer."""
    import jax.numpy as jnp

    from reference import official_bridge_policy as ref
    from reference.kinetix_matrix import AuditState

    build = ref.make_kinetix_env

    def observed_env(*args, **kwargs):
        env = build(*args, **kwargs)
        engine = env.physics_engine
        step = engine.step
        n = env.static_env_params.num_polygons
        require(env.static_env_params.frame_skip == 2, "expected two substeps")
        groups = (
            (engine.poly_poly_pairs, 0, 0),
            (engine.circle_poly_pairs, n, 0),
            (engine.circle_circle_pairs, n, n),
        )

        def observed(state, params, actions):
            nxt, manifolds = step(state, params, actions)
            movable = jnp.r_[state.polygon.inverse_mass, state.circle.inverse_mass] > 0
            touched = state.touched
            for m, (pairs, a, b) in zip(manifolds, groups, strict=True):
                i, j = pairs[:, 0] + a, pairs[:, 1] + b
                eligible = state.collision_matrix[i, j] & (movable[i] | movable[j])
                touched = touched | jnp.any(m.active & eligible)
            return nxt.replace(touched=touched), manifolds

        engine.step = observed
        return env

    with patch.object(ref, "make_kinetix_env", observed_env):
        params, obs, reset, step = ref.simulation(task)
    base = reset.env_state
    movable = np.flatnonzero(
        np.concatenate(
            [
                np.asarray(x.active) & (np.asarray(x.inverse_mass) > 0)
                for x in (base.polygon, base.circle)
            ]
        )
    )
    reset = reset.replace(env_state=AuditState(**vars(base)))
    return params, obs, reset, step, movable


def replay(sim, original, row, actor):
    """Require the deployed policy and original traces to agree at every decision."""
    import jax
    import jax.numpy as jnp

    from reference.kinetix_matrix import bodies

    params, obs, state, step, moving = sim
    require(row["jax"] == jax.__version__, "wrong JAX version")
    require(0 < row["steps"] <= params.max_timesteps, "invalid original length")
    motion = [np.asarray(bodies(state.env_state))[moving]]
    touched = []
    for i, action in enumerate(original["actions"]):
        np.testing.assert_array_equal(np.asarray(obs), original["observations"][i])
        policy_command = -1.0 + (actor(obs) + 1.0) * 0.5 * 2.0
        np.testing.assert_array_equal(policy_command, action)
        state = state.replace(env_state=state.env_state.replace(touched=False))
        before = float(state.env_state.last_distance)
        obs, state, reward, done, info = step(state, jnp.asarray(action))
        require(float(reward) == original["rewards"][i], "original reward drift")
        require(bool(done) == (i + 1 == row["steps"]), "original terminal drift")
        touched.append(bool(state.env_state.touched))
        motion.append(np.asarray(bodies(state.env_state))[moving])
    distance = float(info["distance"])
    dense = (before - distance) * params.dense_reward_scale if before != -1 else 0
    event = EVENTS[round(float(reward) - dense)]
    require(
        bool(info["returned_episode"])
        and int(info["returned_episode_lengths"]) == row["steps"]
        and float(info["returned_episode_returns"]) == row["score"]
        and distance == row["end_distance"]
        and row["event"] == event
        and bool(info["returned_episode_solved"]) == (event == "goal"),
        "original outcome drift",
    )
    positions = np.asarray(motion)
    require(np.isfinite(positions).all(), "nonfinite original state")
    return {
        **original,
        "contacts": np.asarray(touched),
        "q": positions[:, :, :3].reshape(len(positions), -1),
        "v": positions[:, :, 3:].reshape(len(positions), -1),
    }


def intervals(mask):
    """Inclusive one-based decision intervals, including any unpaired tail."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8))).reshape(-1, 2)
    return [[int(a) + 1, int(b)] for a, b in edges]


def contact_metrics(device, native):
    a, b = np.asarray(device) > 0, np.asarray(native) > 0
    left, right = intervals(a), intervals(b)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    counts = {
        "both": int(sum(a & b)),
        "neither": int(sum(~a & ~b)),
        "engine_only": int(sum(a & ~b)),
        "original_only": int(sum(~a & b)),
    }
    return {
        "engine_intervals": left,
        "original_intervals": right,
        "first_engine_minus_original": left[0][0] - right[0][0] if a.any() and b.any() else None,
        "common_disagreements": intervals(a != b),
        "common_counts": counts,
    }


def compare(device, native):
    n = min(len(device["actions"]), len(native["actions"]))
    require(n > 0, "empty trajectory")
    delta = {}
    for key in ("q", "v"):
        a, b = device[key], native[key]
        require(a.shape[1:] == b.shape[1:] and a.shape[1] % 3 == 0, "body layout drift")
        np.testing.assert_array_equal(a[0], b[0])
        delta[key] = (a[1 : n + 1].astype(np.float64) - b[1 : n + 1]).reshape(n, -1, 3)
    q, v = delta["q"], delta["v"]
    angle = q[..., 2]
    errors = {
        "position_l2": np.linalg.norm(q[..., :2], axis=-1),
        "angle_rad": np.abs(np.arctan2(np.sin(angle), np.cos(angle))),
        "linear_velocity_l2": np.linalg.norm(v[..., :2], axis=-1),
        "angular_velocity": np.abs(v[..., 2]),
    }
    action = np.abs(device["actions"][:n] - native["actions"][:n])
    return {
        "common_decisions": n,
        "contacts": contact_metrics(device["contacts"], native["contacts"]),
        "pose": {
            k: {
                "max": float(x.max()),
                "mean": float(x.mean()),
                "last_max": float(x[-1].max()),
                "first_worst_decision": int(x.max(axis=1).argmax() + 1),
            }
            for k, x in errors.items()
        },
        "max_abs_q_unwrapped": float(np.abs(q).max()),
        "max_abs_v": float(np.abs(v).max()),
        "max_abs_action": float(action.max()),
        "first_command_difference": next((i + 1 for i, a in enumerate(action) if a.any()), None),
    }


def arrays(path, expected_hash, steps, *, feedback=False):
    require(sha(path) == expected_hash, "changed trajectory")
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    require(
        steps > 0
        and arrays["actions"].shape == (steps, 6)
        and arrays["rewards"].shape == (steps,)
        and len(arrays["observations"]) == steps
        and all(np.isfinite(x).all() for x in arrays.values()),
        "invalid trajectory",
    )
    if feedback:
        require(
            arrays["v"].shape == arrays["q"].shape
            and arrays["q"].ndim == 2
            and len(arrays["q"]) == steps + 1
            and all(arrays[k].shape == (steps,) for k in ("events", "contacts", "scores"))
            and arrays["contacts"].dtype.kind in "iu"
            and (arrays["contacts"] >= 0).all()
            and not arrays["events"][:-1].any(),
            "invalid feedback tape",
        )
    return arrays


def summary(rows):
    totals = {
        key: sum(r["contacts"]["common_counts"][key] for r in rows)
        for key in ("both", "neither", "engine_only", "original_only")
    }
    n = sum(r["common_decisions"] for r in rows)
    require(n == sum(totals.values()), "contact accounting")
    return {
        "checkpoints": len(rows),
        "common_decisions": n,
        "common_counts": totals,
        "decision_agreement": (totals["both"] + totals["neither"]) / n,
        "different_outcomes": [
            r["update"] for r in rows if r["engine"]["event"] != r["original"]["event"]
        ],
        "pooled_pose": {
            key: {
                "mean": sum(r["pose"][key]["mean"] * r["common_decisions"] for r in rows) / n,
                "max": max(r["pose"][key]["max"] for r in rows),
            }
            for key in rows[0]["pose"]
        },
    }


def audit(job, updates=None, root=Path("reports"), *, archive=False):
    from reference import official_bridge_policy as ref
    from scripts.official_nabla import package_check

    require(re.fullmatch("[a-z0-9-]+", job), "invalid run ID")
    package_check("cheetah-run")
    device = root / "modal" / job
    scores = root / "official/results" / job
    run = device / "bench"
    receipt = read(device / "receipt.json")
    from scripts.family_archive import sources
    feedback_root, feedback_receipt = sources(device)

    def verified(path):
        digest = sha(path)
        base, evidence = (feedback_root, feedback_receipt) if path.is_relative_to(feedback_root) else (device, receipt)
        require(digest == evidence["hashes"][str(path.relative_to(base))], "GPU receipt mismatch")
        return digest

    manifest = feedback_root / "feedback/result.json"
    manifest_hash = verified(manifest)
    feedback, original = read(manifest), read(scores / "native-curve.json")
    name = feedback["task"]
    policy = run / "policy_spec.json"
    require(
        name == original["level"] == read(policy)["task"]["env"]
        and verified(policy) == original["policy"] == feedback["policy"]
        and original["inference"] == sha("upstream/NablaPO/src/nablapo/policy/load.py"),
        "policy or task drift",
    )
    inventory = read("locks/inventory.json")
    require(
        name in inventory["kinetix"]
        and inventory["level_files"][name + ".json"]
        == sha(Path("upstream/Kinetix/kinetix/levels") / (name + ".json")),
        "original level drift",
    )
    ids = [r["update"] for r in original["rows"]]
    require(
        ids
        and ids == sorted(set(ids))
        and ids == [r["update"] for r in feedback["rows"]]
        and (updates is None or (updates and set(updates) <= set(ids))),
        "checkpoint mismatch",
    )
    sim = simulation(name)
    rows = []
    for a, b in zip(feedback["rows"], original["rows"], strict=True):
        u = b["update"]
        if updates is not None and u not in updates:
            continue
        folder = scores / f"{u:06d}"
        trace = feedback_root / f"feedback/{u:06d}.npz"
        require(
            b == read(folder / "native.json")
            and b["level"] == name
            and b["source"] == sha(ref.__file__)
            and a["actor"] == b["actor"] == verified(run / f"ckpt/actor_{u:06d}.npz")
            and a["trace"] == verified(trace),
            "unverified checkpoint pair",
        )
        gpu = arrays(trace, a["trace"], a["steps"], feedback=True)
        require(
            a["event"] == EVENTS[gpu["events"][-1]]
            and a["score"] == float(gpu["scores"][-1])
            and a["steps"] <= sim[0].max_timesteps
            and (a["event"] != "timeout" or a["steps"] == sim[0].max_timesteps),
            "feedback outcome drift",
        )
        tape = arrays(folder / "native.npz", b["trajectory"], b["steps"])
        native = replay(sim, tape, b, ref.load(run, u))
        rows.append(
            {
                "update": u,
                "actor": a["actor"],
                **compare(gpu, native),
                "engine": {k: a[k] for k in ("trace", "event", "score", "steps")},
                "original": {k: b[k] for k in ("trajectory", "event", "score", "steps")},
            }
        )
        if archive:
            path = root / "official/families/contacts" / job / f"{u:06d}.npz"
            path.parent.mkdir(exist_ok=True, parents=True)
            motion = {k:native[k] for k in ("q", "v", "contacts")}
            if path.exists():
                with np.load(path, allow_pickle=False) as previous:
                    require(set(previous) == set(motion) and
                            all(np.array_equal(previous[k], v) for k,v in motion.items()),
                            "previous original motion changed")
            else:
                np.savez_compressed(path, **motion)
            rows[-1]["motion_sha256"] = sha(path)
        print(name, u, rows[-1]["common_decisions"], "common decisions", flush=True)
    return {
        "job": job,
        "task": name,
        "moving_body_ids": sim[-1].tolist(),
        "feedback": manifest_hash,
        "original": sha(scores / "native-curve.json"),
        "source": sha(__file__),
        "scope": "Closed loop. Exact original replay. Contact intervals cover each full episode. "
        "Counts and post-decision pose errors use only the common prefix, one-based decisions. "
        "Position and velocity norms use scene units. Angles wrap to pi. Contact presence "
        "is any eligible overlap in either substep. GPU counts omit pair identity and timing.",
        "summary": summary(rows),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("--updates", nargs="+", type=int)
    parser.add_argument("--archive", action="store_true", help="Save all original poses for paired playback")
    args = parser.parse_args()
    if args.archive and args.updates:
        parser.error("Archive requires all checkpoints")
    result = audit(args.id, args.updates, archive=args.archive)
    folder = Path("reports/official/families/contacts" if args.archive else "runs/family-contacts")
    output = folder / (args.id + ".json")
    write(output, result)
    print(output, json.dumps(result["summary"], indent=2))
