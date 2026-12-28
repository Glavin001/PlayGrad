"""Lossless upstream PPO RunnerState snapshots. Restore with a fresh Kinetix template."""
from hashlib import sha256
import json

import jax
import numpy as np


def schema(state):
    leaves, tree = jax.tree_util.tree_flatten_with_path(state)
    return [jax.tree_util.keystr(key) for key, _ in leaves], tree


def restore(template, root, update):
    names, structure = schema(template)
    if names != json.loads((root / "state_schema.json").read_text()):
        raise ValueError("RunnerState tree differs from the recording")
    path = root / "full" / f"state-{update}.npz"
    with np.load(path, allow_pickle=False) as archive:
        if len(names) != len(archive.files):
            raise ValueError("Incomplete RunnerState")
        leaves = [archive[f"arr_{i}"] for i in range(len(names))]
    for x, y in zip(jax.tree.leaves(template), leaves, strict=True):
        if np.shape(x) != y.shape or np.asarray(x).dtype != y.dtype:
            raise ValueError("Incompatible RunnerState leaf")
    return jax.tree.unflatten(structure, leaves)


def record(state, root, update):
    if int(state.update_step) != update or int(state.train_state.step) != update * 8 * 4:
        raise ValueError("Unexpected rollout or optimizer cadence")
    if update == 0:
        (root / "full").mkdir()
        (root / "state_schema.json").write_text(json.dumps(schema(state)[0], indent=2) + "\n")
    path = root / "full" / f"state-{update}.npz"
    leaves = [np.asarray(x) for x in jax.tree.leaves(state)]
    if any(a.dtype.hasobject for a in leaves):
        raise TypeError("Object arrays cannot be serialized")
    with path.open("xb") as stream:
        np.savez(stream, *leaves)
    restored = restore(state, root, update)
    for x, y in zip(leaves, jax.tree.leaves(restored), strict=True):
        if x.tobytes() != y.tobytes():
            raise ValueError("RunnerState roundtrip changed data")
    with (root / "states.jsonl").open("a") as stream:
        row = dict(update=update, decisions=update*2048, optimizer_steps=int(state.train_state.step),
                   leaves=len(leaves), bytes=path.stat().st_size,
                   sha256=sha256(path.read_bytes()).hexdigest(), roundtrip=True)
        print(json.dumps(row), file=stream)
