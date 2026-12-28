"""Inspect only the first original Kinetix batch with a non-event early ending."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.environment.ued import ued

from playgrad.files import read, sha, write
from playgrad.procedural.coverage import raw
from playgrad.procedural.worker import pack
from scripts.procedural_controls import CONTROLS, policies, seed_for

ROOT = Path("runs/procedural-expanded")
OUT = Path("reports/procedural-expanded")


def inspect():
    invalid = read(ROOT / "l-native.json")["invalid"]
    first = invalid[0]["index"] // 16 * 16
    group = [r for r in invalid if first <= r["index"] < first + 16]
    p = ued.EnvParams()
    f = ued.static_env_params_from_size("l")
    reset = ued.make_reset_fn_sample_kinetix_level(p, f, ued.UEDParams())
    env = make_kinetix_env(
        ActionType.CONTINUOUS,
        ObservationType.SYMBOLIC_FLAT,
        None,
        p,
        f,
        auto_reset=False,
    )
    score = env.compute_reward_info

    def observed(state, manifolds):
        event, info = score(state, manifolds)
        return event, dict(info, hard_event=event)

    env.compute_reward_info = observed

    def episode(state, actions):
        def advance(carry, command):
            state, done = carry
            _, nxt, reward, ended, info = env.step(
                jax.random.PRNGKey(0), state, command, p
            )
            nxt = jax.tree.map(lambda a, b: jnp.where(done, a, b), state, nxt)
            return (nxt, done | ended), (
                jnp.where(done, 0.0, reward),
                jnp.where(done, 0, info["hard_event"]),
                ended & ~done,
            )

        return jax.lax.scan(advance, (state, jnp.array(False)), actions)

    ids = range(first, first + 16)
    seeds = [seed_for("l", "oracle", i) for i in ids]
    scenes = [reset(jax.random.PRNGKey(s)) for s in seeds]
    states = jax.tree.map(lambda *xs: jnp.stack(xs), *scenes)
    run = jax.jit(jax.vmap(jax.vmap(episode, (None, 0))))
    commands = np.stack([policies("l", i) for i in ids])
    (end, _), (rewards, events, done) = jax.device_get(run(states, commands))
    rows = []
    with np.load(ROOT / "l-oracle.npz", allow_pickle=False) as reference:
        for item in group:
            i = item["index"]
            j = item["policy"]
            off = i - first
            scene = pack(scenes[off], p, f)
            assert raw(scene) == reference["hashes"][i]
            bad = {}
            for path, x in jax.tree_util.tree_leaves_with_path(end):
                loc = np.argwhere(np.isnan(x[off, j]))
                if len(loc):
                    bad[jax.tree_util.keystr(path)] = loc.tolist()
            rows.append(
                {
                    **item,
                    "policy_name": CONTROLS[j],
                    "reset_hash": raw(scene),
                    "replay_step": int(done[off, j].argmax() + 1),
                    "replay_event": int(events[off, j].sum()),
                    "same_rewards": np.array_equal(
                        rewards[off, j], reference["rewards"][i, j]
                    ),
                    "nan_indices": bad,
                }
            )
    return {
        "diagnostic": sha(__file__),
        "source": sha("upstream/Kinetix/kinetix/environment/env.py"),
        "batch_start": first,
        "total_invalid": len(invalid),
        "rows": rows,
    }


if __name__ == "__main__":
    report = inspect()
    write(OUT / "early-inspection.json", report)
    print(report)
