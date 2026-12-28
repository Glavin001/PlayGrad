"""Score every family checkpoint with original, closed-loop Kinetix/Jax2D.

Keep the historical 5 x 33 lanes fixed. Reload only the NumPy actor at each
boundary. The native worker resets the whole world, including solver history.
"""

import argparse
import json
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

from playgrad.families import digest, unpack
from playgrad.family_task import commands, features, velocities
from playgrad.files import read, sha
from playgrad.inference import load
from reference.family_eval import worker

BATCH = 5
STARTS = 33
ARCHIVE = (0, 64, 16, 32, 48)


def panel(level, active, start, exchange, policies):
    n = len(policies) * STARTS
    count = BATCH * STARTS
    live = np.arange(count) < n
    score, effort = np.zeros((2, count), float)
    steps, event, contacts = np.zeros((3, count), np.int32)
    limit = level.params["max_timesteps"]
    state = start
    restored = None
    for t in range(limit):
        obs = features(level, np.float32(state["q"]), np.float32(state["v"]))
        raw = np.vstack(
            [
                actor(x)
                for actor, x in zip(
                    policies, np.split(obs[:n], len(policies)), strict=True
                )
            ]
        )
        action = np.zeros((count, 6), np.float32)
        action[:n] = commands(raw, active)
        if t == 0:
            opening = action.copy()
            opening_raw = raw.copy()
        state = exchange({"actions": action.tolist(), "live": live.tolist()})
        done = np.asarray(state["done"])
        hard = np.asarray(state["event"])
        if state["restore"]:
            restored = state["restore"]
        if np.any(done[live] != ((hard[live] != 0) | (t + 1 == limit))):
            raise RuntimeError("Unexpected native episode ending")
        steps[live] += 1
        score[live] += np.asarray(state["reward"])[live]
        contacts[live] += np.asarray(state["contact"])[live]
        event[live] = hard[live]
        effort[live] += (action[live].astype(float) ** 2).sum(1)
        live &= ~done
        if not live.any():
            break
    if live.any() or not restored or not np.isfinite(score).all():
        raise RuntimeError("Incomplete or nonfinite rollout")
    rows = []
    for i in range(n):
        e = int(event[i])
        rows.append(
            {
                "variant": i % STARTS,
                "steps": int(steps[i]),
                "event": e,
                "success": e == 1,
                "hazard": e == -1,
                "terminated": bool(e),
                "truncated": e == 0,
                "score": float(score[i]),
                "effort": float(effort[i]),
                "contact_steps": int(contacts[i]),
                "opening_raw": opening_raw[i].tolist(),
                "opening_action": opening[i].tolist(),
            }
        )
    return [rows[i : i + STARTS] for i in range(0, n, STARTS)], restored


def summarize(rows):
    return {
        "trials": len(rows),
        "successes": sum(r["success"] for r in rows),
        "hazards": sum(r["hazard"] for r in rows),
        "timeouts": sum(r["truncated"] for r in rows),
        **{
            "average_" + k: float(np.mean([r[k] for r in rows]))
            for k in ("score", "steps", "effort")
        },
    }


def transitions(stages):
    def wins(stage):
        return {r["variant"] for r in stage["fresh"]["rows"] if r["success"]}

    changes = []
    for before, after in pairwise(stages):
        old, new = wins(before), wins(after)
        changes.append(
            {
                "previous": before["update"],
                "update": after["update"],
                "gained": sorted(new - old),
                "lost": sorted(old - new),
                "delta": len(new) - len(old),
            }
        )
    return changes


def compare(run, stages):
    original = read(run / "original.json")
    differences = []
    trials = 0
    for stage in stages:
        u = stage["update"]
        label = {0: "initial", 64: "trained"}.get(u, f"update-{u}")
        if original["checkpoints"][label] != stage["snapshot_sha256"]:
            raise ValueError("Actor differs from archived run")
        archived = read(run / f"original-{label}.json")
        for row, ref in zip(
            [stage["canonical"], *stage["fresh"]["rows"]], archived, strict=True
        ):
            trials += 1
            expected = {
                k: ref[k]
                for k in (
                    "variant",
                    "steps",
                    "event",
                    "score",
                    "terminated",
                    "truncated",
                )
            }
            expected["contact_steps"] = sum(bool(touch) for touch in ref["contacts"])
            expected["opening_action"] = ref["actions"][0]
            for key, val in expected.items():
                if row[key] != val:
                    differences.append(
                        {
                            "update": u,
                            "variant": row["variant"],
                            "field": key,
                            "actual": row[key],
                            "expected": val,
                        }
                    )
    return {"trials": trials, "differences": differences}


def evaluate(package, run, preflight=False):
    start = time.monotonic()
    level, _, _, info = unpack(package)
    trained = read(run / "training.json")
    if trained["level"] != level.level_id or any(
        trained[k] != info[k] for k in ("active", "scene_sha256", "xml_sha256")
    ):
        raise ValueError("Run and package differ")
    starts = velocities(level, evaluation=True)
    if (
        len(starts) != STARTS
        or trained["updates"] != 64
        or not trained["uninterrupted"]
    ):
        raise ValueError("Expected a matched uninterrupted 64-update family run")
    ids = list(ARCHIVE)
    history = None
    if not preflight:
        history = read(run / "history.json")
        if (
            history["updates"] != 64
            or len(history["rows"]) != 65
            or history["method"] != trained["method"]
        ):
            raise ValueError("Missing dense snapshots")
        ids.extend(u for u in range(65) if u not in ARCHIVE)
    rows = {}
    for u in ids:
        path = run / f"ckpt/actor_{u:06d}.npz"
        if history:
            full = run / f"ckpt/full_{u:06d}.npz"
            entry = history["rows"][u]
            if (
                entry["update"] != u
                or entry["actor"] != sha(path)
                or entry["full"] != sha(full)
            ):
                raise ValueError("Checkpoint hash mismatch")
        rows[u] = {
            "update": u,
            "decisions": 128 * u,
            "snapshot": path.name,
            "snapshot_sha256": sha(path),
        }
    v0 = np.tile(starts, (BATCH, 1))
    batches = []
    with worker() as exchange:
        initial = exchange(
            {
                "level": level.level_id,
                "velocity": v0.tolist(),
                "slots": list(level.slots),
                "dense": True,
            }
        )
        if (
            initial["limit"] != level.params["max_timesteps"]
            or initial["frame_skip"] != level.fixed["frame_skip"]
        ):
            raise ValueError("Non-native clock")
        np.testing.assert_allclose(initial["v"], v0, atol=1e-6, rtol=0)
        for left in range(0, len(ids), BATCH):
            t0 = time.monotonic()
            subset = ids[left : left + BATCH]
            state = exchange({"restart": True}) if left else initial
            for key in ("q", "v"):
                np.testing.assert_array_equal(initial[key], state[key])
            actors = [load(run, u, raw=True) for u in subset]
            results, restored = panel(level, info["active"], state, exchange, actors)
            for u, group in zip(subset, results, strict=True):
                rows[u].update(
                    canonical=group[0],
                    all=summarize(group),
                    fresh={**summarize(group[1:]), "rows": group[1:]},
                )
            batches.append(
                {
                    "updates": subset,
                    "restore": restored,
                    "seconds": time.monotonic() - t0,
                }
            )
            print(
                level.level_id,
                subset,
                [rows[u]["all"]["successes"] for u in subset],
                round(time.monotonic() - start, 1),
                flush=True,
            )
    stages = [rows[u] for u in sorted(rows)]
    result = {
        "run": str(run),
        "method": trained["method"],
        "level": level.level_id,
        "backend": "kinetix_jax2d_cpu",
        "fresh_seed": 95002,
        "active": info["active"],
        "fresh_protocol": "32 velocity perturbations, with canonical reset separate",
        "reset_sha256": digest(starts.tolist()),
        "policy_spec_sha256": sha(run / "policy_spec.json"),
        "source_sha256": sha("locks/sources.txt"),
        "batches": batches,
        "elapsed_s": time.monotonic() - start,
        "stages": stages,
        "transitions": transitions(stages),
    }
    if preflight:
        result.update(
            comparison=compare(run, stages), reference_sha256=sha(run / "original.json")
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file")
    result = evaluate(args.package, args.run, args.preflight)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as stream:
        json.dump(
            result, stream, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        stream.write("\n")
    if args.preflight and result["comparison"]["differences"]:
        raise SystemExit("Preflight differs from archived trajectories")
