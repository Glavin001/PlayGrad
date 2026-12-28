"""Record live, uninterrupted NablaPO/SHAC snapshots at the upstream actor-save hook.

The pinned trainer saves its light actor at update zero and after each requested
interval, but prunes full snapshots and omits the reset pool and random stream.
This hook is specific to its single-stream, no-collector, no-EMA configuration.
"""

import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core import checkpoint, targets, trainer

from playgrad.files import sha, write
from scripts.critic_replay import instrument


def _trees(local, method):
    if (
        local["use_collector"]
        or local["actor_ema"] is not None
        or local["wmodel"] is not None
        or local["aux_st"]
    ):
        raise ValueError(
            "Expected live actor, no replay collector, auxiliary model or world model"
        )
    trees = {
        "actor": local["actor"],
        "critic": local["critic"],
        "cnorm": local["cnorm"],
        "opt_actor": local["st_a"],
        "opt_critic": local["st_c"],
        "sampler": local["samp"],
        "key": local["key"],
        "state": local["state"],
        "probs": local["probs"],
    }
    if method == "nablapo":
        buf = local["buf"]
        trees["opt_targets"] = buf["opt"]
        # NPZ lacks a portable bfloat16 dtype. Promotion to float32 is lossless.
        trees["target_buffer"] = jax.tree.map(
            lambda x: x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x,
            {k: v for k, v in buf.items() if k != "opt"},
        )
    elif "opt" in local["buf"]:
        raise ValueError("Expected direct-gradient SHAC configuration")
    return trees


@contextmanager
def capture(out, updates, method):
    """Use around one fresh upstream learn() with run.ckpt_every=1."""
    if method not in ("nablapo", "shac") or updates < 1:
        raise ValueError("Expected nablapo or shac with at least one update")
    out = Path(out)
    backup = out / ".dense"
    save = checkpoint.save
    rows, gradients, windows = [], [], []

    def append(tape):
        windows.append({k: np.array(v, copy=True) for k, v in tape.items()})

    def report(it, action, parameter, loss, tape):
        append(tape)
        gradients.append(
            {
                "update": int(it),
                "action_gradient_l2": float(action),
                "regression_gradient_l2": np.asarray(parameter).tolist(),
                "regression_loss": float(loss),
            }
        )

    def keep(path, trees, meta):
        save(path, trees, meta)
        if not path.name.startswith("actor_"):
            return
        # Require the actual pinned call path, never guess a state from another
        # callback or silently regenerate initialization from a seed.
        light = sys._getframe(1)
        runner = light.f_back
        if (
            light.f_code.co_name != "save_light"
            or runner.f_code is not trainer.Trainer.run.__code__
        ):
            raise RuntimeError("Unexpected upstream checkpoint call site")
        local = runner.f_locals
        u = meta["update"]
        if (
            u != len(rows)
            or u != local["it"]
            or path != out / f"ckpt/actor_{u:06d}.npz"
            or meta["actor"] != "live"
        ):
            raise RuntimeError(
                "Expected one light actor per consecutive update starting at zero"
            )
        if u == 0:
            backup.mkdir()
        full = backup / f"full_{u:06d}.npz"
        save(
            full,
            _trees(local, method),
            {**meta, "method": method, "n_ema": local["n_ema"], "dense": 1},
        )
        rows.append(
            {
                "update": u,
                "env_steps": meta["env_steps"],
                "actor": sha(path),
                "full": sha(full),
            }
        )
        if u and method == "shac":
            outs = local["outs"]
            tape = {
                k: outs[k]
                for k in ("r", "term", "done", "v2", "index", "cobs", "cobs_pre")
            }
            tape.update({"term_" + k: v for k, v in outs["terms"].items()})
            tape.update(actor_key=local["k1"], critic_key=local["k2"])
            append(tape)

    with ExitStack() as stack:
        if method == "nablapo":
            stack.enter_context(
                patch.object(
                    targets, "make_update", instrument(targets.make_update, report)
                )
            )
        stack.enter_context(patch.object(checkpoint, "save", keep))
        yield
        jax.effects_barrier()
    if len(rows) != updates + 1 or len(windows) != updates:
        raise RuntimeError("Incomplete dense training history")
    if method == "nablapo":
        if [r["update"] for r in gradients] != list(range(1, updates + 1)):
            raise RuntimeError("Missing regression record")
        write(
            out / "gradients.json",
            {"rows": gradients, "paired_updates": list(range(1, updates + 1))},
        )
    # Check the last snapshot against upstream's independent full save. The
    # extra keys are additive and never enter the upstream optimizer.
    path = out / f"ckpt/full_{updates:06d}.npz"
    original, _ = checkpoint.read(path)
    recorded, _ = checkpoint.read(backup / path.name)
    for k, v in original.items():
        np.testing.assert_array_equal(recorded[k], v, err_msg=k)
    for row in rows:
        u = row["update"]
        src = backup / f"full_{u:06d}.npz"
        src.replace(out / "ckpt" / src.name)
    backup.rmdir()
    dest = out / "windows.npz"
    np.savez_compressed(
        dest, **{k: np.stack([w[k] for w in windows]) for k in windows[0]}
    )
    write(
        out / "history.json",
        {
            "method": method,
            "updates": updates,
            "rows": rows,
            "windows": sha(dest),
            "uninterrupted": True,
            "format": "nablapo.ckpt/1",
            "rollout": ["key", "state", "probs"],
            "collector": False,
            "target_buffer_bfloat16_as_float32": method == "nablapo",
        },
    )
