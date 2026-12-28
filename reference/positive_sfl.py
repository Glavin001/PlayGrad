"""Recover native command prefixes for the last SFL-positive layout without a control."""

import argparse
from pathlib import Path

import jax
import numpy as np
import optax
from flax.training.train_state import TrainState
from kinetix.util.learning import general_eval

from playgrad.files import read, sha, write
from reference.kinetix_sfl_prefix import ATTEMPTS, HASHES, Record, prepare
from reference.positive_controls import replay
from scripts.positive_cases import decode

SOURCE = Path("reports/kinetix_sfl_original.json")
NAME = "l/h17_unicycle"
AGENT = "sfl-1m-envs"


def run(root):
    prior = read(SOURCE)
    initial = read(root / "planar.json")["levels"]
    ready = [
        name
        for name, row in initial.items()
        if not row["original_wins"]
        and any(a["wins_by_id"][name]["original"] for a in prior["agents"].values())
    ]
    if ready != [NAME] or any(sha(p) != v for p, v in prior["source_sha256"].items()):
        raise ValueError("The previous native evaluation or remaining case changed")
    if HASHES[AGENT] != prior["agents"][AGENT]["sha256"] or prior["attempts_per_level"] != ATTEMPTS:
        raise ValueError("Expected the archived SFL policy and attempt count")
    names, params, env, network, levels, _, settings = prepare(AGENT, "l")
    slot = names.index(NAME)
    train = TrainState.create(apply_fn=network.apply, params=params, tx=optax.identity())
    recorder = Record(env)

    @jax.jit
    def rollout(key):
        _, ret, _, length, info = general_eval(
            key, recorder, settings, train, levels, 256, len(names), keep_states=False
        )
        t = length[slot] - 1
        return (
            info["categories"][:, slot],
            length[slot],
            ret[slot],
            info["returned_episode"][t, slot],
            info["returned_episode_solved"][t, slot],
        )

    # Keep the 40 original levels together to preserve the categorical sampling keys.
    # Execute independent attempts one at a time to limit peak memory.
    key = jax.random.split(jax.random.PRNGKey(prior["prng_key"]), 3)[1]
    outcomes = []
    for i, k in enumerate(jax.random.split(key, ATTEMPTS)):
        outcomes.append(jax.device_get(rollout(k)))
        print(NAME, i, int(outcomes[-1][1]), bool(outcomes[-1][-1]), flush=True)
    actions, lengths, returns, done, solved = map(np.stack, zip(*outcomes, strict=True))
    if not done.all() or not np.isfinite(returns).all():
        raise ValueError("Incomplete native result")
    raw = actions.transpose(1, 0, 2).astype(np.int8)
    raw[np.arange(256)[:, None] >= lengths] = -1
    commands, used = decode(raw)
    with np.load(root / "actions.npz", allow_pickle=False) as bank:
        np.testing.assert_array_equal(commands[:, 0], bank[NAME][:ATTEMPTS, 0])
    jax.clear_caches()
    original = replay(NAME, commands, used)
    out = root / "live_commands.npz"
    np.savez_compressed(out, commands=commands)
    write(
        root / "live.json",
        {
            "level": NAME,
            "agent": AGENT,
            "archive_sha256": sha(out),
            "source_sha256": sha(SOURCE),
            "collector_sha256": sha(__file__),
            "record_sha256": sha("reference/kinetix_sfl_prefix.py"),
            "prepare_sha256": sha("reference/kinetix_sfl_port.py"),
            "available_decisions": used.tolist(),
            "discrete_wins": np.flatnonzero(solved).tolist(),
            "discrete_return": returns.tolist(),
            "archived_win_count": prior["agents"][AGENT]["wins_by_id"][NAME]["original"],
            "continuous": original,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
