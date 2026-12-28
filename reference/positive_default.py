"""Recover the original public SFL pinball actions at the published evaluation settings."""

import argparse
import time
from pathlib import Path

import jax
import numpy as np
import optax
from flax.training.train_state import TrainState
from kinetix.util.learning import general_eval

from playgrad.files import read, sha, write
from reference.kinetix_sfl_prefix import ATTEMPTS, HASHES, Record, prepare
from reference.positive_controls import replay
from scripts.positive_cases import AGENTS, decode

SOURCE = Path("reports/kinetix_sfl_original.json")
BANK = Path("reports/planar-positive")
LEVEL = "l/hard_pinball"


def record(agent, source):
    started = time.monotonic()
    archived = source["agents"][agent]
    if archived["sha256"] != HASHES[agent]:
        raise ValueError("Changed public checkpoint")
    names, params, env, network, levels, _, settings = prepare(agent, "l")
    if settings.max_timesteps != 256 or names != [
        n for n in read("locks/inventory.json")["kinetix"] if n.startswith("l/")
    ]:
        raise ValueError("Changed original batch or time limit")
    slot = names.index(LEVEL)
    train = TrainState.create(
        apply_fn=network.apply, params=params, tx=optax.identity()
    )
    recorder = Record(env)

    @jax.jit
    def rollout(key):
        _, returns, _, length, info = general_eval(
            key, recorder, settings, train, levels, 256, len(names), keep_states=False
        )
        ends = (length - 1, np.arange(len(names)))
        return (
            info["categories"][:, slot],
            length[slot],
            returns[slot],
            info["returned_episode"][ends],
            info["returned_episode_solved"][ends],
        )

    # Match make_eval_fn's key splits and level order. Execute attempts serially
    # to avoid a large temporary rollout on the shared two-core CPU.
    key = jax.random.split(jax.random.PRNGKey(source["prng_key"]), 3)[1]
    rows = []
    for i, attempt_key in enumerate(jax.random.split(key, ATTEMPTS)):
        rows.append(jax.device_get(rollout(attempt_key)))
        print(agent, i, int(rows[-1][1]), bool(rows[-1][-1][slot]), flush=True)
    actions, lengths, returns, ended, solved = map(np.stack, zip(*rows, strict=True))
    if not ended.all() or not np.isfinite(returns).all():
        raise ValueError("Missing terminal or nonfinite return")
    raw = actions.transpose(1, 0, 2).astype(np.int8)
    raw[np.arange(256)[:, None] >= lengths] = -1
    commands, used = decode(raw)
    with np.load(BANK / "actions.npz", allow_pickle=False) as bank:
        start = AGENTS.index(agent) * ATTEMPTS
        np.testing.assert_array_equal(
            commands[:, 0], bank[LEVEL][start : start + ATTEMPTS, 0]
        )
    differences = {
        name: [archived["wins_by_id"][name]["original"], int(hits)]
        for name, hits in zip(names, solved.sum(0), strict=True)
        if archived["wins_by_id"][name]["original"] != hits
    }
    return commands, {
        "policy_seconds": time.monotonic() - started,
        "archived_wins": archived["wins_by_id"][LEVEL]["original"],
        "discrete_wins": np.flatnonzero(solved[:, slot]).tolist(),
        "discrete_return": returns.tolist(),
        "available_decisions": used.tolist(),
        "all_large_levels_win_count_differences": differences,
        "batch_size": len(names),
    }


def run(out):
    prior = read(SOURCE)
    if (
        prior["attempts_per_level"] != ATTEMPTS
        or prior["prng_key"] != 1
        or any(sha(p) != v for p, v in prior["source_sha256"].items())
    ):
        raise ValueError("Original evaluation settings changed")
    out.mkdir(exist_ok=False, parents=True)
    commands, results = {}, {}
    for agent in AGENTS:
        commands[agent], results[agent] = record(agent, prior)
        jax.clear_caches()
    np.savez_compressed(out / "actions.npz", **commands)
    for agent in AGENTS:
        row = results[agent]
        row["continuous"] = replay(LEVEL, commands[agent], row["available_decisions"])
    sources = [
        SOURCE,
        BANK / "actions.npz",
        Path(__file__).relative_to(Path.cwd()),
        "reference/positive_controls.py",
        "reference/kinetix_matrix_long.py",
        "reference/kinetix_sfl_prefix.py",
        "reference/kinetix_sfl_port.py",
        "scripts/positive_cases.py",
        "scripts/kinetix_sfl_fetch.py",
    ]
    write(
        out / "native.json",
        {
            "level": LEVEL,
            "agents": results,
            "jax": jax.__version__,
            "key": prior["prng_key"],
            "archive_sha256": sha(out / "actions.npz"),
            "sources": {str(p): sha(p) for p in sources},
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
