"""Validate action banks inside the isolated, pinned Kinetix CPU interpreter."""

import argparse
from pathlib import Path

import jax
import numpy as np
from kinetix.util.saving import load_from_json_file

from playgrad.files import read, sha, write
from reference.kinetix_matrix_long import runner
from scripts.kinetix_matrix_policy import signature


def replay(level, commands, lengths):
    initial, fixed, params = load_from_json_file(level)
    done, won, reward, xy = jax.device_get(runner(fixed)(initial, commands, params))
    if not np.isfinite(reward).all() or not np.isfinite(xy).all() or not (done.sum(1) == 1).all():
        raise ValueError("Invalid original outcome")
    decisions = done.argmax(1) + 1
    valid = np.arange(256)[None, :] < np.asarray(lengths)[:, None]
    # Hardware padding after a recorded command prefix is never scored.
    wins = (won & valid).any(1)
    steps = np.minimum(decisions, lengths)
    returns = np.where(valid, reward, 0).sum(1, dtype=np.float64)
    return {
        "actions_sha256": signature(commands),
        "wins": np.flatnonzero(wins).tolist(),
        "steps": steps.tolist(),
        "unfinished": np.flatnonzero(decisions > lengths).tolist(),
        "return": returns.tolist(),
    }


def run(source):
    inputs = read(source / "inputs.json")
    if sha(source / "actions.npz") != inputs["archive_sha256"]:
        raise ValueError("Unverified action bank")
    records = {}
    with np.load(source / "actions.npz", allow_pickle=False) as bank:
        for name, entry in inputs["levels"].items():
            commands = bank[name]
            if signature(commands) != entry["actions_sha256"]:
                raise ValueError("Action digest drifted")
            r = records[name] = replay(name, commands, entry["available_decisions"])
            print(name, len(r["wins"]), r["wins"], flush=True)
    write(
        source / "original.json",
        {
            "levels": records,
            "inputs_sha256": sha(source / "inputs.json"),
            "source": sha("locks/sources.txt"),
            "jax": jax.__version__,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    run(parser.parse_args().source)
