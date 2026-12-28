"""Execute the precomputed positive controls once per backend and record misses."""

import argparse
import time
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.positive_controls import BASE, CASES, HORIZON, N, signature

BACKENDS = ("original", "port")


def load(root):
    descriptor = read(root / "selection.json")
    archive = root / "actions.npz"
    if (
        sha(archive) != descriptor["actions_sha256"]
        or sha(BASE) != descriptor["baseline_sha256"]
        or tuple(descriptor["levels"]) != CASES
        or sha("scripts/positive_controls.py") != descriptor["schedules_sha256"]
    ):
        raise ValueError("changed screening panel")
    with np.load(archive, allow_pickle=False) as z:
        for name in CASES:
            a = z[name]
            level = descriptor["levels"][name]
            source = Path("upstream/Kinetix/kinetix/levels") / (name + ".json")
            if (
                sha(source) != level["level_sha256"]
                or a.shape != (N, HORIZON, 6)
                or signature(a) != level["actions_sha256"]
            ):
                raise ValueError("invalid source or action trace " + name)
            yield name, a


def original(name, a):
    import jax

    from reference.kinetix_matrix_long import load_from_json_file, runner

    state, fixed, params = load_from_json_file(name)
    assert params.max_timesteps == HORIZON
    done, won, reward, xy = jax.device_get(runner(fixed)(state, a, params))
    if not np.isfinite(xy).all() or not np.all(done.sum(1) == 1) or np.any(won & ~done):
        raise ValueError("nonfinite pose or missing termination")
    return done.argmax(1) + 1, won.any(1), reward.sum(1), jax.__version__


def port(name, a):
    import mujoco

    from playgrad.levels import Level
    from scripts.kinetix_matrix_port import batch

    level = Level(name)
    if getattr(level, "score_pairs", ()) or level.params["max_timesteps"] != HORIZON:
        raise ValueError("unsupported batched scoring")
    steps, events, _, reward = batch(level, a)
    return steps, events == 1, reward.sum(1), mujoco.__version__


def collect(root, backend):
    simulate = original if backend == "original" else port
    start = time.monotonic()
    for name, a in load(root):
        path = root / backend / (name + ".json")
        if path.exists():
            raise FileExistsError(path)
        steps, won, score, version = simulate(name, a)
        if not np.isfinite(score).all() or min(steps) < 1 or max(steps) > HORIZON:
            raise ValueError("invalid trajectory")
        write(
            path,
            {
                "actions_sha256": signature(a),
                "steps": steps.tolist(),
                "score": score.tolist(),
                "won": won.tolist(),
                "version": version,
            },
        )
        print(
            backend,
            name,
            int(won.sum()),
            round(time.monotonic() - start, 2),
            flush=True,
        )


def example(root, name, a, index, ref, cpu):
    """Independently reproduce the positive on the ordinary scalar runtime."""
    from playgrad import runtime

    task = "kinetix/" + name
    start = runtime.reset(task)
    steps = cpu["steps"][index]
    controls = a[index, :steps].tolist()
    final = runtime.replay(task, start, controls)[-1]
    if (
        final["event"] != 1
        or final["step"] != steps
        or not final["terminated"]
        or abs(final["score"] - cpu["score"][index]) > 1e-5
    ):
        raise ValueError("scalar port disagrees on " + name)
    trace = {
        "task": task,
        "state": start,
        "actions": controls,
        "schedule": index,
        "original_steps": ref["steps"][index],
        "port_steps": steps,
        "schedule_sha256": signature(a[index]),
        "port_score": final["score"],
    }
    path = root / "examples" / (name + ".json")
    write(path, trace)
    return {
        "schedule": index,
        "trace": str(path.relative_to(root)),
        "sha256": sha(path),
        "original_steps": trace["original_steps"],
        "port_steps": steps,
    }


def summarize(root):
    records = {}
    paths = {}
    for name, a in load(root):
        results = []
        for backend in BACKENDS:
            path = root / backend / (name + ".json")
            paths[str(path.relative_to(root))] = sha(path)
            row = read(path)
            if row["actions_sha256"] != signature(a) or not all(
                len(row[key]) == N for key in ("won", "steps", "score")
            ):
                raise ValueError("inconsistent schedule or count")
            results.append(row)
        ref, cpu = results
        shared = np.flatnonzero(np.logical_and(ref["won"], cpu["won"])).tolist()
        records[name] = {
            "original_wins": sum(ref["won"]),
            "port_wins": sum(cpu["won"]),
            "both": shared,
            "example": example(root, name, a, shared[0], ref, cpu) if shared else None,
        }
    positives = [n for n, r in records.items() if r["both"]]
    misses = [n for n, r in records.items() if not r["both"]]
    summary = {
        "levels": records,
        "positives": positives,
        "misses": misses,
        "episodes_per_engine": len(records) * N,
        "selection_sha256": sha(root / "selection.json"),
        "results_sha256": paths,
        "sources": {
            s: sha(s)
            for s in (
                "scripts/positive_replay.py",
                "reference/kinetix_matrix_long.py",
                "scripts/kinetix_matrix_port.py",
                "playgrad/levels.py",
                "locks/sources.txt",
            )
        },
        "scope": "Selected examples only. No parity, learning or held-out estimates.",
    }
    write(root / "summary.json", summary)
    print(len(positives), "shared examples", positives)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=(*BACKENDS, "summarize"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.mode == "summarize":
        summarize(args.root)
    else:
        collect(args.root, args.mode)
