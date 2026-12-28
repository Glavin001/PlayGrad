"""One canonical m/arm_left opening-swap test plus archived training diagnostics."""

import argparse
from pathlib import Path

import numpy as np

from playgrad.families import unpack
from playgrad.family_task import commands, features
from playgrad.files import read, sha, write
from playgrad.inference import load
from reference.family_eval import worker

ROOT = Path("reports/modal")
RUNS = {
    "progress": ROOT / "family-arm-001/task",
    "native": ROOT / "native-arm-001/task",
}
PACKAGE = Path("runs/families/m/arm_left")
OUT = Path("reports/arm-diagnostic")
WINDOW = 4
EPS = (0.003, 0.001)


def archive():
    meta = {name: read(run / "training.json") for name, run in RUNS.items()}
    for k in (
        "active",
        "level",
        "xml_sha256",
        "scene_sha256",
        "seed",
        "reset_pool_sha256",
        "transitions",
    ):
        if meta["progress"][k] != meta["native"][k]:
            raise ValueError("Different pilot setup")
    init = [run / "ckpt/actor_000000.npz" for run in RUNS.values()]
    with np.load(init[0]) as first, np.load(init[1]) as second:
        for k in first:
            if k.startswith("actor/"):
                np.testing.assert_array_equal(first[k], second[k])
    original = {}
    for name, run in RUNS.items():
        trial = read(run / "original-trained.json")[0]
        if trial["variant"] != 0:
            raise ValueError("Expected canonical start")
        np.testing.assert_array_equal(trial["v0"], np.zeros(6))
        original[name] = {
            "actor": sha(run / "ckpt/actor_000064.npz"),
            "trace": sha(run / "original-trained.json"),
            "opening": trial["actions"][:WINDOW],
            "first_scores": trial["scores"][:WINDOW],
            "steps": trial["steps"],
            "event": trial["event"],
            "score": trial["score"],
            "contacts": [
                [i + 1, pairs] for i, pairs in enumerate(trial["contacts"]) if pairs
            ],
        }
    return original


def probe():
    original = archive()
    level, _, _, info = unpack(PACKAGE)
    if info["active"] != [0, 1] or level.goal_pairs != [(5, 7)]:
        raise ValueError(f"Unexpected bindings or roles {level.goal_pairs}")
    base, positive = (np.array(original[k]["opening"]) for k in ("native", "progress"))
    direction = positive - base
    # Paired infinitesimal moves in the recorded winning opening's direction.
    # Neither policy is re-optimized. Only the two swapped prefixes continue.
    initial = [positive, base] + [
        base + sign * eps * direction for eps in EPS for sign in (1, -1)
    ]
    prefixes = np.float32(initial)
    if abs(prefixes).max() > 1.0 or np.any(prefixes[:, :, 2:]):
        raise ValueError("Invalid prefix")
    actors = [load(RUNS[k], 64) for k in ("native", "progress")]
    n = len(initial)
    traces = [[] for _ in initial]
    live = np.ones(n, bool)
    score = np.zeros(n)
    restored = None
    with worker() as exchange:
        state = exchange(
            {
                "level": level.level_id,
                "velocity": [level.reset()["v"]] * n,
                "slots": list(level.slots),
            }
        )
        pairs = state["pairs"]
        if state["limit"] != 256 or state["frame_skip"] != 2:
            raise ValueError("Unexpected episode clock")
        np.testing.assert_allclose(
            state["q"], np.tile(level.reset()["q"], (n, 1)), atol=1.0e-6, rtol=0
        )
        for t in range(256):
            if t < WINDOW:
                actions = prefixes[:, t]
            else:
                obs = features(level, np.float32(state["q"]), np.float32(state["v"]))
                actions = np.zeros((n, 6), np.float32)
                for i, policy in enumerate(actors):
                    actions[i] = commands(policy(obs[i : i + 1]), info["active"])[0]
            state = exchange({"actions": actions.tolist(), "live": live.tolist()})
            restored = state["restore"] or restored
            for i in np.flatnonzero(live):
                event = int(state["event"][i])
                if state["done"][i] != (event != 0 or t == 255):
                    raise RuntimeError("Unexpected end")
                score[i] += state["reward"][i]
                traces[i].append(
                    {
                        "action": actions[i, :2].tolist(),
                        "contacts": [pairs[p] for p in state["contact"][i]],
                        "event": event,
                        "score": float(score[i]),
                    }
                )
                live[i] = not state["done"][i] and (i < 2 or t + 1 < WINDOW)
            if not live.any():
                break
    if live.any() or not restored:
        raise ValueError("Unfinished canonical test")
    winners = {}
    for i, (first, rest) in enumerate((("progress", "native"), ("native", "progress"))):
        records = traces[i]
        np.testing.assert_allclose(
            [x["score"] for x in records[:4]],
            original[first]["first_scores"],
            atol=2e-6,
            rtol=0,
        )
        winners[first + "_then_" + rest] = {
            "steps": len(records),
            "score": records[-1]["score"],
            "event": records[-1]["event"],
            "contacts": [
                [i + 1, x["contacts"]] for i, x in enumerate(records) if x["contacts"]
            ],
            "commands": [x["action"] for x in records],
            "scores": [x["score"] for x in records],
        }
    differences = []
    for i, eps in enumerate(EPS):
        plus, minus = traces[2 + 2 * i : 4 + 2 * i]
        if any(x["contacts"] or x["event"] for x in plus + minus):
            raise ValueError("Nonsmooth opening probe")
        differences.append(
            {
                "epsilon": eps,
                "plus": plus,
                "minus": minus,
                "d_score_d_fraction": [
                    (x["score"] - y["score"]) / (2 * eps)
                    for x, y in zip(plus, minus, strict=True)
                ],
            }
        )
    return {
        "level": level.level_id,
        "backend": "kinetix_jax2d_cpu",
        "canonical": True,
        "restore": restored,
        "initial_actors_equal": True,
        "bindings": info["bindings"],
        "source": sha("locks/sources.txt"),
        "manifest": sha(PACKAGE / "manifest.json"),
        "reference": original,
        "swaps": winners,
        "finite_differences": differences,
    }


def training(slug):
    run = ROOT / ("dense-" + slug) / "task"
    result = read(run / "training.json")
    if result["active"] != [0, 1] or result["transitions"] != 8192:
        raise ValueError("Unexpected training contract")
    with np.load(run / "windows.npz", allow_pickle=False) as a:
        age = a["term_age"]
        event = a["term_event"]
        reward = a["r"]
        np.testing.assert_array_equal(a["term"], event != 0)
        np.testing.assert_array_equal(a["done"], (event != 0) | (age == 255))
        np.testing.assert_array_equal(a["cobs_pre"].shape, (64, 4, 32, 14))
        np.testing.assert_array_equal(reward[age == 0], event[age == 0])
        if int((age == 0).sum()) != result["episode_starts"]:
            raise ValueError("Start count mismatch")
        stats = {
            "method": result["method"],
            "seed": result["seed"],
            "training_windows": sha(run / "windows.npz"),
            "starts": result["episode_starts"],
            "first_four": int((age < 4).sum()),
            "first_26": int((age < 26).sum()),
            "updates_with_starts": int((age == 0).any((1, 2)).sum()),
            "goals": int((event == 1).sum()),
            "hazards": int((event == -1).sum()),
            "timeouts": int(((age == 255) & (event == 0)).sum()),
            "nonzero_dense": int((abs(reward - event) > 1.0e-7).sum()),
            "median_abs_dense": float(np.median(abs(reward - event))),
            "goal_ages": age[event == 1].tolist(),
        }
        if "grad_a" in a:
            grad = a["grad_a"]
            stats["action_gradient_norm_by_motor"] = np.linalg.norm(
                grad.reshape(-1, 2), axis=0
            ).tolist()
            stats["early_action_gradient_nonzero_by_motor"] = (
                (abs(grad[age < 4]) > 1.0e-8).sum(0).tolist()
            )
            stats["saturated_policy"] = int((abs(a["a_pi"]) >= 1).any(-1).sum())
    path = Path("reports/dense") / slug / "dense.json"
    snapshots = read(path)["stages"]
    if len(snapshots) != 65:
        raise ValueError("Expected 65 checkpoints")
    for i, s in enumerate(snapshots):
        if s["update"] != i or s["snapshot_sha256"] != sha(
            run / f"ckpt/actor_{i:06d}.npz"
        ):
            raise ValueError("Policy mismatch")
    rows = [s["canonical"] for s in snapshots]
    stats.update(
        canonical_report=sha(path),
        canonical_goals=[
            [u, r["steps"]] for u, r in enumerate(rows) if r["event"] == 1
        ],
        canonical_hazards=sum(r["event"] == -1 for r in rows),
        canonical_timeout=sum(r["event"] == 0 for r in rows),
        canonical_final=rows[-1],
    )
    return stats


def describe():
    controls = ROOT / "windows-001/levels/m/arm_left/windows.json"
    windows = read(controls)["windows"]
    return {
        "runs": [
            training(f"arm-{method}-{seed}")
            for seed in (90, 92)
            for method in ("nablapo", "shac", "ppo")
        ],
        "prior_gradient_probe": sha(controls),
        "native_score_by_horizon": {
            str(h): windows["native_score_" + str(h)]["by_binding"]
            for h in (1, 4, 8, 16)
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", type=Path, default=OUT)
    args = p.parse_args()
    write(args.out / "training.json", describe())
    write(args.out / "canonical.json", probe())
