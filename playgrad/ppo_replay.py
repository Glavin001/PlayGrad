"""H4 closed-loop evaluation with a trusted, locally exported Kinetix PPO policy."""
from pathlib import Path

import jax
from jax import export
import jax.numpy as jnp
import numpy as np

from playgrad.files import read, sha
from scripts.ppo_device_deps import ensure

LEVEL = "s/h4_thrust_aim"
COUNT = 20
HORIZON = 256
WEIGHTS = "6dce094884ca23f2da8d6ecfe0c7939e2b94601951f3569d265253bd658a7fee"


def load(root, digest, level):
    """The caller must supply a trusted manifest digest before deserialization."""
    folder = Path(root)
    manifest = folder/"actor.json"
    if sha(manifest) != digest:
        raise ValueError("PPO manifest mismatch")
    meta = read(manifest)
    if meta.get("matmul_precision") != "highest" or not meta.get("dots"):
        raise ValueError("PPO export requires explicit highest dot precision")
    if (meta["checkpoint"] != WEIGHTS or meta["level"] != LEVEL or level.level_id != LEVEL
            or meta["batch"] != COUNT or meta["horizon"] != HORIZON
            or meta["shapes"] != len(level.bodies) or meta["movers"] != list(level.slots)
            or meta["platforms"] != ["cpu", "cuda"] or level.fixed["frame_skip"] != 2):
        raise ValueError("Wrong h4 policy, model or shape layout")
    if sha(folder/"actor.jax") != meta["sha256"] or sha(folder/"reference.npz") != meta["reference"]:
        raise ValueError("PPO package hash mismatch")
    ensure(folder)
    actor = export.deserialize(bytearray((folder/"actor.jax").read_bytes()))
    if actor.platforms != ("cpu", "cuda"):
        raise ValueError("Incorrect export targets")
    with np.load(folder/"reference.npz", allow_pickle=False) as arrays:
        data = dict(arrays)
    return actor.call, data, meta


def pair_mask(level, pair, dist):
    """Translate the last substep's decoded physical pairs into h4 entity masks."""
    shapes = np.asarray(level.shape_ids)
    a = jnp.asarray(shapes[level.model.pair_geom1])[pair]
    b = jnp.asarray(shapes[level.model.pair_geom2])[pair]
    live = ((pair >= 0) & (dist <= 0)).astype(jnp.int32)
    rows = jnp.arange(pair.shape[0])[:, None]
    n = len(level.bodies)
    hit = jnp.zeros((pair.shape[0], n, n), jnp.int32).at[rows, a, b].max(live)
    return (hit | hit.swapaxes(-1, -2)).astype(bool)


def scan(level, actor, initial, advance, keys, horizon):
    """One XLA scan. Only the caller's advance function performs physics."""
    def body(carry, _):
        old, mask, key = carry
        categories, key, value = actor(old.q, old.v, mask, key)
        command = jnp.where(categories == 2, -1., categories.astype(jnp.float32))
        new, hits = advance(old, command)
        live = (old.event == 0) & (old.step < HORIZON)

        def keep(a, b):
            return jnp.where(live.reshape((-1,)+(1,)*(a.ndim-1)), b, a)

        state = jax.tree.map(keep, old, new)
        output = (jnp.where(live[:, None], categories, -1), value, key, state.q, state.v)
        return (state, keep(mask, hits), key), output

    n = len(level.bodies)
    mask = jnp.zeros((COUNT, n, n), bool)
    (final, _, _), evidence = jax.lax.scan(body, (initial, mask, keys), None, length=horizon)
    return final, evidence


def evaluate(level, initial, advance, package, digest, backend, horizon=HORIZON, *, diagnostics=None):
    if not 1 <= horizon <= HORIZON:
        raise ValueError("Invalid h4 horizon")
    actor, data, meta = load(package, digest, level)
    run = jax.jit(lambda state, keys:scan(level, actor, state, advance, keys, horizon))
    final, (actions, value, keys, q, v) = jax.device_get(run(initial, data["keys"]))
    if not all(np.isfinite(arr).all() for arr in (value, q, v, *final)):
        raise FloatingPointError("Nonfinite h4 trajectory")
    if diagnostics is not None:
        # Preserve the real outputs even if one of the parity assertions fails.
        diagnostics.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(diagnostics/"raw.npz", categories=actions, value=value, q=q, v=v,
                            lengths=final.step, events=final.event, next_keys=keys[0])
    np.testing.assert_array_equal(actions[0], data["first"])
    np.testing.assert_array_equal(keys[0], data["next_keys"])
    np.testing.assert_allclose(value[0], data["value"], atol=1e-4, rtol=1e-4)
    live = np.arange(horizon)[:, None] < final.step
    if (np.any(actions[~live] != -1) or np.any(actions[live] < 0)
            or np.any(actions[live] >= [3, 3, 3, 3, 2, 2])
            or not np.isin(final.event, [-1, 0, 1]).all()
            or np.any((final.event == 0) & (final.step != horizon))):
        raise ValueError("Invalid action or outcome sequence")
    stats = dict(backend=backend, jax=jax.__version__, package=digest, policy=meta,
                 attempts=COUNT, horizon=horizon, completed=horizon == HORIZON,
                 first_value_max_abs=float(abs(value[0]-data["value"]).max()),
                 actions_verified_at_reset=int(actions[0].size),
                 wins=int((final.event == 1).sum()), outcomes=final.event.tolist(),
                 lengths=final.step.tolist(), mean_length=float(final.step.mean()))
    return stats, dict(categories=actions, value=value, q=q, v=v)


def replay_cuda(sim, package, digest, horizon=HORIZON, *, diagnostics=None):
    """Call from the same CUDA process after its h4 Engine is initialized."""
    from playgrad.engine import Engine, require_cuda
    require_cuda()
    if not isinstance(sim, Engine) or sim.backend != "nabla_cuda":
        raise ValueError("Expected NablaEngine")

    def advance(state, commands):
        new, (_, _, pair, dist) = sim.trace_step(state, commands)
        return new, pair_mask(sim.level, pair[:, -1], dist[:, -1])

    return evaluate(sim.level, sim.reset(COUNT), advance, package, digest, sim.backend, horizon, diagnostics=diagnostics)
