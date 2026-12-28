"""Retain the original Kinetix non-event early ends. Recover only the unsaved oracle segment."""

import os
import time
from datetime import UTC, datetime

import numpy as np

from playgrad.files import sha, write
from scripts.procedural_controls import HORIZON, policies, seed_for
from scripts.procedural_expanded import ROOT, N, provenance


def native(size, count):
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.environment.ued import ued

    from playgrad.procedural.coverage import raw
    from playgrad.procedural.worker import pack

    p, f = ued.EnvParams(), ued.static_env_params_from_size(size)
    assert p.max_timesteps == HORIZON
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
            # All post-terminal samples are masked out of every statistic.
            nxt = jax.tree.map(lambda a, b: jnp.where(done, a, b), state, nxt)
            return (nxt, done | ended), (
                jnp.where(done, 0.0, reward),
                jnp.where(done, 0, info["hard_event"]),
                ended & ~done,
            )

        return jax.lax.scan(advance, (state, jnp.array(False)), actions)[1]

    run = jax.jit(jax.vmap(jax.vmap(episode, (None, 0))))
    for split in ("oracle",):
        batches, hashes = [], []
        for start in range(0, count, 16):
            ids = range(start, min(start + 16, count))
            states = [reset(jax.random.PRNGKey(seed_for(size, split, i))) for i in ids]
            hashes.extend(raw(pack(s, p, f)) for s in states)
            states = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
            batches.append(
                jax.device_get(run(states, np.stack([policies(size, i) for i in ids])))
            )
        rewards, events, done = [np.concatenate(v) for v in zip(*batches, strict=True)]
        if not np.isfinite(rewards).all() or not (done.sum(-1) == 1).all():
            raise RuntimeError("Invalid native trajectory")
        steps = done.argmax(-1) + 1
        event = events.sum(-1).astype(np.int8)
        invalid = np.argwhere((event == 0) & (steps != HORIZON))
        print("Native early endings without event", invalid, flush=True)
        np.savez_compressed(
            ROOT / f"{size}-{split}.npz",
            rewards=rewards,
            events=event,
            steps=steps,
            hashes=hashes,
        )
        print(size, split, "original successes", (event == 1).sum(0))

        return [
            {
                "index": int(i),
                "seed": seed_for(size, split, int(i)),
                "policy": int(j),
                "step": int(steps[i, j]),
                "event": int(event[i, j]),
            }
            for i, j in invalid
        ]


if __name__ == "__main__":
    import jax

    initial = provenance()
    utc = datetime.now(UTC)
    start = time.monotonic()
    if not (ROOT / "l-heldout.npz").exists():
        raise RuntimeError("Run the original paired worker first")
    invalid = native("l", N)
    elapsed = time.monotonic() - start
    if initial != provenance():
        raise RuntimeError("Source files changed during execution")
    write(
        ROOT / "l-native.json",
        {
            "n": N,
            "stage": "native",
            "size": "l",
            "started": utc.isoformat(),
            "elapsed_seconds": elapsed,
            "versions": {"jax": jax.__version__},
            "sources": initial,
            "cpus": sorted(os.sched_getaffinity(0)),
            "retry": "oracle only",
            "invalid": invalid,
            "retry_script": sha(__file__),
            "source_step": sha("upstream/Kinetix/kinetix/environment/env.py"),
        },
    )
