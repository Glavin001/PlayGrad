"""Recheck published positive examples on original Kinetix, with no policy checkpoint."""

import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from reference.positive_controls import replay
from scripts.kinetix_matrix_policy import signature


def run(root, out):
    if out.exists():
        raise FileExistsError(out)
    summary = read(root / "summary.json")
    results = {}
    for name in summary["new_shared"]:
        example = summary["levels"][name]["example"]
        path = root / example["path"]
        record = read(path)
        if sha(path) != example["sha256"] or record["task"] != "kinetix/" + name:
            raise ValueError("Wrong example or task")
        actions = np.float32(record["original_actions"])
        expected = record["result"]
        if (
            actions.shape != (expected["original_steps"], 6)
            or signature(actions) != expected["actions_sha256"]
        ):
            raise ValueError("Changed winning prefix")
        padded = np.zeros((1, 256, 6), dtype=np.float32)
        padded[0, : len(actions)] = actions
        measured = replay(name, padded, [len(actions)])
        if (
            measured["unfinished"]
            or measured["wins"] != [0]
            or measured["steps"] != [len(actions)]
        ):
            raise ValueError("Original scalar episode did not reach the archived goal")
        # Recreate the original 20-attempt batch to distinguish a batching
        # discrepancy in Jax2D from a changed command stream.
        if name != "l/h17_unicycle" or expected["source"] != "sfl-1m-envs":
            raise ValueError("No original native bank for this example")
        directory = Path("reports/planar-positive")
        source = read(directory / "live.json")
        if sha(directory / "live_commands.npz") != source["archive_sha256"]:
            raise ValueError("Changed 20-attempt batch")
        with np.load(directory / "live_commands.npz", allow_pickle=False) as archive:
            bank = archive["commands"]
        index = expected["index"]
        np.testing.assert_array_equal(bank[index], padded[0])
        batch = replay(name, bank, source["available_decisions"])
        if index not in batch["wins"] or batch["steps"][index] != len(actions):
            raise ValueError("Original batch did not reach the archived goal")
        np.testing.assert_allclose(
            batch["return"][index], expected["original_return"], atol=1e-5, rtol=0
        )
        delta = abs(measured["return"][0] - expected["original_return"])
        results[name] = {
            "example_sha256": sha(path),
            "goal_step": measured["steps"][0],
            "return": measured["return"][0],
            "single_return_abs_delta": delta,
            "single_return_within_1e_minus_5_abs": delta <= 1e-5,
            "batch_size": len(bank),
            "batch_return": batch["return"][index],
            "batch_goal_step": batch["steps"][index],
        }
    write(
        out,
        {
            "summary_sha256": sha(root / "summary.json"),
            "source_sha256": sha(__file__),
            "results": results,
        },
    )
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.input, args.out)
