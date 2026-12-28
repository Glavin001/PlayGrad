"""Cross the frozen EMA network and observation statistics in the original game."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from nablapo.core import checkpoint
from playgrad.files import read, sha, write
from reference import official_bridge_policy as ref
from scripts.official_nabla import require, package_check
from scripts.transfer_drift import rows

HERE = Path(__file__).resolve().parent
GAMES = ("cartpole", "wheel", "arm", "walker", "halfcheetah", "hopper", "h4-disk")


def pairs(updates, focus=None):
    """Keep every diagonal, both directions of each boundary and a Cartpole anchor."""
    plan = {(u, u) for u in updates}
    for a, b in zip(updates, updates[1:]):
        plan.update(((a, b), (b, a)))
    if focus is not None:
        require(focus in updates, "Missing reference actor")
        for u in updates:
            plan.update(((focus, u), (u, focus)))
    return sorted(plan)


def crossing(weights, stats):
    """Keep all EMA network tensors. Replace exactly the saved input mean and variance."""
    norm = {f"actor/['obs_norm'][{i}]" for i in range(2)}
    require(weights.keys() == stats.keys() and norm < weights.keys(), "checkpoint schema drift")
    for k in weights:
        require((k in norm or k.startswith("actor/['net'][")) and
                weights[k].shape == stats[k].shape and weights[k].dtype == stats[k].dtype,
                "incompatible actor arrays")
    return {k: stats[k] if k in norm else a for k, a in weights.items()}


def measure(game):
    job = f"transfer-{game}-001"
    task, run, archive, records = rows(job)
    sim = ref.simulation(task)
    sources = {r["update"]: r["actor_sha256"] for r in records}
    receipt = read(run.parent/"receipt.json")["hashes"]
    focus = None
    if game == "cartpole":
        selection = "feedback/selection.json"
        require(sha(run.parent/selection) == receipt[selection], "changed selection")
        focus = read(run.parent/selection)["peak"]
    actors = {}
    for u, digest in sources.items():
        name = f"ckpt/actor_{u:06d}.npz"
        require(receipt["bench/"+name] == digest, "unverified actor")
        arrays, meta = checkpoint.read(run/name)
        require(meta["update"] == u and meta["actor"] == "ema", "wrong actor")
        actors[u] = arrays, meta
    result = []
    for w, n in pairs(list(sources), focus):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            if w == n:
                replay = ref.episode(run, task, w, out, sim)
                require(replay == read(archive/f"{w:06d}/native.json"), f"failed replay at {w}")
            else:
                # Intercept only the in-memory array read. The upstream policy, scoring
                # and simulator are unchanged. No hybrid is saved as a real checkpoint.
                arrays = crossing(actors[w][0], actors[n][0])
                with patch.object(ref.checkpoint, "read", return_value=(arrays, actors[w][1])) as loader:
                    replay = ref.episode(run, task, w, out, sim)
                    loader.assert_called_once_with(run/f"ckpt/actor_{w:06d}.npz")
            result.append(dict(network=w, normalization=n,
                               **{k: replay[k] for k in ("event", "score", "steps", "trajectory")}))
    data = dict(run=job, task=task, anchor=focus, actors=sources, source=sha(__file__),
                evaluator=sha(ref.__file__), manifest=sha(archive/"native-curve.json"),
                episodes=result)
    write(HERE/(game+".json"), data)
    print(game, len(sources), "identical controls,", len(result), "total episodes", flush=True)
    for a, b in zip(records, records[1:]):
        if a["outcome"] == "goal" and b["outcome"] != "goal":
            print("lost", a["update"], b["update"],
                  [r["event"] for r in result if {r["network"],r["normalization"]} ==
                   {a["update"], b["update"]}], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", choices=GAMES, nargs="+")
    package_check("cheetah-run")
    for game in parser.parse_args().games:
        measure(game)
