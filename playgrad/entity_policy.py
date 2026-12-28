"""A slot-independent symbolic Kinetix policy over typed body and link records."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core import checkpoint

from playgrad import mixed, observations
from playgrad.families import inputs
from playgrad.family_task import commands

# Capacities of the large preset. Each physical joint gives two directed records.
ROWS, BODY, LINK, HIDDEN = 16 + 12 + 2, 29, 22, 29
A = slice(4, 4 + BODY)
B = slice(A.stop, A.stop + BODY)
EDGE = slice(B.stop, B.stop + LINK)
AUTO, DIRECTION = EDGE.stop, EDGE.stop + 1
WIDTH = DIRECTION + 1 + 6
assert mixed.WIDTH == 2 * HIDDEN + 6


def records(level, obs):
    """Gather endpoints before pooling. Never encode a slot or canonical ID.

    Preserve all base shape features, then type, vertices, triangle flag,
    radius and gravity. The relation field preserves native joint/thruster
    features, including local anchors and one-hot motor/thrust bindings.
    """
    p, c = np.asarray(obs.polygons), np.asarray(obs.circles)
    if (
        p.shape[1] != 27
        or c.shape[1] != 19
        or obs.joints.shape[1] != LINK
        or obs.thrusters.shape[1] != 8
    ):
        raise ValueError("unsupported entity observation schema")
    n = len(p)
    bodies = np.zeros((n + len(c), BODY), np.float32)
    bodies[:n, :16], bodies[n:, :16] = p[:, :16], c[:, :16]
    bodies[:n, 16], bodies[n:, 17] = 1, 1
    bodies[:n, 18:27], bodies[n:, 27] = p[:, 17:26], c[:, 16]
    bodies[:n, 28], bodies[n:, 28] = p[:, -1], c[:, -1]
    active = np.r_[obs.polygon_mask, obs.circle_mask]
    # Neither masked bodies nor inactive devices contribute records.
    rows = np.zeros((ROWS, WIDTH), np.float32)
    slots = np.flatnonzero(active)
    if len(slots) > 16 or not len(slots):
        raise ValueError("invalid active body count")
    rows[: len(slots), :2] = bodies[slots, 16:18]
    rows[: len(slots), A] = bodies[slots]
    cursor = len(slots)
    devices = level.scene["env_state"]["joint"]
    for i in np.flatnonzero(obs.joint_mask):
        a, b = np.asarray(obs.joint_indexes[i])
        if not active[a] or not active[b]:
            raise ValueError("link uses inactive body")
        rows[cursor, 2] = 1
        rows[cursor, A], rows[cursor, B] = bodies[a], bodies[b]
        rows[cursor, EDGE] = obs.joints[i]
        rows[cursor, AUTO] = devices[i % len(devices)].get("motor_auto", False)
        rows[cursor, DIRECTION] = 1 if i >= len(devices) else -1
        cursor += 1
    for i in np.flatnonzero(obs.thruster_mask):
        body = int(obs.thruster_indexes[i])
        if not active[body]:
            raise ValueError("thruster uses inactive body")
        rows[cursor, 3] = 1
        rows[cursor, A] = bodies[body]
        rows[cursor, EDGE.start : EDGE.start + 8] = obs.thrusters[i]
        cursor += 1
    rows[:cursor, -6:] = np.isin(np.arange(6), inputs(level)[0])
    if not np.isfinite(rows).all():
        raise ValueError("invalid entity observation")
    # Canonical reduction order for bitwise reproducible CPU replays. The
    # network's symmetric reduction remains invariant without this sort.
    rows[:cursor] = rows[np.lexsort(rows[:cursor].T)]
    return rows


class Observer:
    """Use native symbolic_entity features. Contact attention is unused."""

    def __init__(self, level):
        self.level = level
        self.active = inputs(level)[0]
        self.ids = tuple(b["canonical_id"] for b in level.bodies)
        if len(set(self.ids)) != len(self.ids) or [
            b["id"] for b in level.bodies
        ] != list(range(len(self.ids))):
            raise ValueError("ambiguous canonical ID or invalid slot")
        self.observe = jax.jit(observations.make_observer(level))
        self.pairs = np.zeros((len(level.bodies),) * 2, bool)

    def __call__(self, state):
        raw = observations.observe_state(self.observe, state, self.pairs)
        return records(self.level, jax.device_get(raw))


def encoder(seed):
    rng = np.random.default_rng(seed)

    def layer(n):
        return jnp.asarray(rng.normal(size=(n, HIDDEN)) * np.sqrt(2 / n), jnp.float32)

    return {
        "input": layer(WIDTH - 6),
        "hidden": layer(HIDDEN),
        "bias": jnp.zeros(HIDDEN),
    }


def pool(weights, rows):
    """Shared learned Deep Sets transform with explicit padding exclusion."""
    live = jnp.any(rows[..., :4] != 0, axis=-1, keepdims=True)
    x = jnp.arcsinh(jnp.where(live, rows[..., :-6], 0.0))
    x = jax.nn.silu(x @ weights["input"] + weights["bias"])
    x = jax.nn.silu(x @ weights["hidden"])
    avg = jnp.sum(jnp.where(live, x, 0), axis=-2) / jnp.maximum(
        jnp.sum(live, axis=-2), 1
    )
    peak = jnp.max(jnp.where(live, x, -jnp.inf), axis=-2)
    peak = jnp.where(jnp.any(live, axis=-2), peak, 0)
    mask = jnp.max(jnp.where(live, rows[..., -6:], 0), axis=-2)
    return jnp.concatenate((avg, peak, mask), axis=-1)


def forward(net, norm, rows):
    x = pool(net["encoder"], rows)
    mu = mixed.policy({"net": net["head"], "obs_norm": norm[:2]}, x, x[..., :0])
    return jnp.where(x[..., -6:] != 0, mu, 0.0), x


@jax.jit
def predict(params, norm, rows):
    mu, x = forward(params["net"], norm, rows)
    # Keep the value gradient out of the policy's entity encoder.
    return mu, mixed.value_fn(params["critic"], jax.lax.stop_gradient(x))


@jax.jit
def infer(actor, rows):
    return forward(actor["net"], actor["obs_norm"], rows)[0]


def load(run, step=8):
    """Restore an actor-only NPZ using the fixed schema. No training rows needed."""
    arrays, meta = checkpoint.read(Path(run) / f"ckpt/actor_{step:06d}.npz")
    if meta.get("method") != "ppo" or meta.get("update") != step:
        raise ValueError("incorrect checkpoint")
    initial = mixed.initialize(0)
    template = {
        "net": {"encoder": encoder(0), "head": initial["params"]["net"]},
        "obs_norm": initial["norm"][:2],
    }
    actor = checkpoint.restore(arrays, "actor", template)
    mixed.finite(actor)
    return jax.device_put(actor)


def action(actor, observer, state):
    if state["terminated"] or state["truncated"]:
        raise ValueError("reset before choosing a control")
    mu = np.asarray(infer(actor, observer(state)))
    a = observer.active
    return commands(mu[a], a).tolist() if a else [0.0] * 6
