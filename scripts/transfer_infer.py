"""Run an exported final specialist with NumPy and the official NablaPO loader."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from nablapo.policy import load


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def predictor(directory):
    spec = read(directory/"policy_spec.json")
    if sha(directory/"actor.npz") != spec["provenance"]["weights_sha256"]:
        raise ValueError("Corrupt weights")
    actor = load(directory)
    net = spec["network"]
    if net["goal_dim"] != 0 or net["action_dim"] != 6 or spec["control"]["action_mode"] != "normalized":
        raise ValueError("Unsupported control")
    empty_goal = np.empty((1,0),np.float32)

    def act(observation):
        x = np.asarray(observation, np.float32)
        if x.shape != (net["hist_dim"],) or not np.isfinite(x).all():
            raise ValueError("Expected one finite symbolic-flat observation")
        y = actor.targets(actor.act(x[None], empty_goal))[0]
        # Retain the affine map's float32 rounding, as in the original replay.
        return -1.0 + (y + 1.0) * 0.5 * 2.0

    return act


def benchmark(directory, panel):
    """One warmup from the example. Then every final named observation exactly once."""
    act = predictor(directory)
    with np.load(directory/"example.npz") as data:
        np.testing.assert_array_equal(act(data["observation"]),data["command"])
    job = directory.name
    summary = read(panel/"summary.json")
    cases = summary["runs"][job]["cases"]
    samples = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("once")
        for level,row in sorted(cases.items()):
            path = panel/"episodes"/job/level/"final/native.npz"
            if sha(path) != row["final"]["trajectory"]:
                raise ValueError("Trace changed")
            with np.load(path,allow_pickle=False) as z:
                obs, expected = z["observations"],z["actions"]
            if len(obs) != row["final"]["steps"]:
                raise ValueError("Incomplete replay")
            replay = []
            for x in obs:
                t = time.perf_counter_ns()
                y = act(x)
                samples.append(time.perf_counter_ns()-t)
                replay.append(y)
            np.testing.assert_array_equal(replay,expected)
    forbidden = {"jax","mujoco","nablaengine","flax","kinetix","playgrad","optax","nablapo.core"}
    if forbidden.intersection(sys.modules):
        raise RuntimeError("Unexpected simulator or training import")
    with np.load(directory/"actor.npz") as arrays:
        parameters = sum(arrays[k].size for k in arrays if k.startswith("net/"))
        normalization = sum(arrays[k].size for k in arrays if k.startswith("obs_norm/"))
    return dict(cases=len(cases),decisions=len(samples),exact=True,policy_sha256=sha(directory/"policy_spec.json"),
                panel_sha256=sha(panel/"summary.json"), trainable=parameters, normalization=normalization,
                bytes=(directory/"actor.npz").stat().st_size, numpy=np.__version__,
                warnings=sorted(set(str(w.message) for w in caught)),
                median_us=float(np.median(samples)/1000),p95_us=float(np.percentile(samples,95)/1000))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("directory",type=Path)
    ap.add_argument("--panel",type=Path,help="Verify and time every recorded final input")
    args = ap.parse_args()
    if args.panel:
        print(json.dumps(benchmark(args.directory,args.panel),indent=2,allow_nan=False))
    else:
        act = predictor(args.directory)
        with np.load(args.directory/"example.npz") as demo:
            output = act(demo["observation"])
            np.testing.assert_array_equal(output,demo["command"])
            print(output.tolist())
