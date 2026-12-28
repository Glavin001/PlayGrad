"""Measure the exported H4 controller in an isolated Python process with only NumPy installed."""

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path("reports/dense/play")
LAUNCHES, WARMUP, CALLS = 5, 128, 512
# The canonical reset followed by a deterministic range of synthetic, finite
# feedback inputs. This tests inference cost without any game rollout.
OBS = [[0.8075001239776611, 3.724999964237213, 0.0, 0.0]] + [
    [0.55 + i / 32, 3.725 - i / 8, (i % 7 - 3) / 2, -i / 10] for i in range(1, 32)
]
WORKER = """
import time
clock = time.perf_counter_ns
entered = clock()
import os
import sys
sys.path.insert(0, os.getcwd())
import h4_numpy
imported = clock()
control = h4_numpy.load(sys.argv[1])
loaded = clock()
action = control(OBS[0])
first = clock()
for j in range(warmup):
    control(OBS[j % len(OBS)])
elapsed = []
for j in range(calls):
    x = OBS[j % len(OBS)]
    start = clock()
    control(x)
    elapsed.append(clock() - start)
import json
import importlib.util
assert all(importlib.util.find_spec(name) is None for name in (
    "playgrad", "nablapo", "nablaengine", "jax", "mujoco", "kinetix", "torch"))
assert not any("/work/" in p or "site-packages" in p for p in sys.path)
assert h4_numpy.np.__file__.startswith(os.getcwd()+"/numpy/")
print(json.dumps(dict(entered=entered, imported=imported, loaded=loaded,
    first=first, elapsed=elapsed, action=action, predictions=[control(x) for x in OBS])))
"""


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def deploy(dest):
    """Copy only the distribution, compiled NumPy extension and its bundled libraries."""
    dest = Path(dest)
    source = Path(np.__file__).resolve().parent
    for folder in [source, source.with_name("numpy.libs")]:
        if folder.is_dir():
            shutil.copytree(folder, dest / folder.name, ignore=shutil.ignore_patterns("__pycache__"))
    for path in ("actors.json", "h4_numpy.py"):
        shutil.copyfile(ROOT / path, dest / path)
    names = []
    for row in json.loads((dest / "actors.json").read_text()):
        name = f"{row['method']}-{row['seed']}"
        names.append(name)
        (dest / name / "ckpt").mkdir(parents=True)
        for path in ("policy_spec.json", f"ckpt/actor_{row['update']:06d}.npz"):
            shutil.copyfile(ROOT / name / path, dest / name / path)
    return names


def invoke(dest, name, warmup=WARMUP, calls=CALLS):
    """perf_counter_ns shares a monotonic clock across these Linux processes."""
    setup = f"OBS={OBS!r}\nwarmup={warmup}\ncalls={calls}\n"
    cmd = [sys.executable, "-I", "-S", "-B", "-c", setup + WORKER, name]
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    begin = time.perf_counter_ns()
    result = subprocess.check_output(cmd, cwd=dest, env=env, timeout=30)
    data = json.loads(result)
    t, i, l, f = (data[k] for k in ("entered", "imported", "loaded", "first"))
    if not begin < t < i < l < f or len(data["elapsed"]) != calls:
        raise ValueError("Invalid timing")
    return {
        "startup": t - begin,
        "imports": i - t,
        "load": l - i,
        "first": f - l,
        "cold_total": f - begin,
    }, data


def distribution(ns):
    q = np.asarray(ns, float) / 1000
    return {
        "n": len(q),
        "mean": float(q.mean()),
        **{f"p{k}": float(np.percentile(q, k)) for k in (0, 50, 95, 99, 100)},
    }


def inventory(name):
    (path,) = (ROOT / name / "ckpt").glob("actor_*.npz")
    with np.load(path, allow_pickle=False) as archive:
        expected = {f"actor/['net'][{i}][{j}]" for i in range(3) for j in range(2)}
        norm = {f"actor/['obs_norm'][{j}]" for j in range(2)}
        if set(archive.files) != (expected | norm | {"__meta__"}):
            raise ValueError("Unexpected parameters")
        if any(archive[k].dtype != np.float32 for k in expected | norm):
            raise ValueError("Expected float32")
        net = sum(archive[k].size for k in expected)
        stats = sum(archive[k].size for k in norm)
    return {
        "network": net,
        "normalizer": stats,
        "parameter_bytes": (net + stats) * 4,
        "file_bytes": path.stat().st_size,
        "sha256": digest(path),
    }


def summarize(cold, warm):
    return {
        "cold_us": {key: distribution([r[key] for r in cold]) for key in cold[0]},
        "warm_us": distribution(warm),
    }


def benchmark():
    if len(os.sched_getaffinity(0)) != 1:
        raise RuntimeError("Pin to one CPU before measuring")
    with tempfile.TemporaryDirectory() as dest:
        names = deploy(dest)
        cold, warm, outputs = {n: [] for n in names}, {n: [] for n in names}, {}
        for _ in range(LAUNCHES):
            for n in names:
                timing, data = invoke(dest, n)
                if (
                    data["action"] != data["predictions"][0]
                    or outputs.setdefault(n, data["predictions"]) != data["predictions"]
                ):
                    raise ValueError("Changing deterministic control")
                cold[n].append(timing)
                warm[n].extend(data["elapsed"])
    rows = {
        n: dict(
            **inventory(n), **summarize(cold[n], warm[n]), canonical=outputs[n][0], launches_ns=cold[n]
        )
        for n in names
    }
    pooled = summarize([r for n in names for r in cold[n]], [t for n in names for t in warm[n]])
    return {
        "actors": rows,
        "pooled": pooled,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "system": platform.system(),
        "machine": platform.machine(),
        "kernel": platform.release(),
        "affinity": sorted(os.sched_getaffinity(0)),
        "openblas_threads": 1,
        "launches": LAUNCHES,
        "calls_per_launch": CALLS,
        "warmup_per_launch": WARMUP,
        "observation_cycle": OBS,
        "manifest_sha256": digest(ROOT / "actors.json"),
        "example_sha256": digest(ROOT / "h4_numpy.py"),
        "benchmark_sha256": digest(Path(__file__)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New latency JSON file")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    report = benchmark()
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["pooled"], indent=2))
