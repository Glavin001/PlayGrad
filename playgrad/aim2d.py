"""Player-1 gallery in JAX. Default open layout, unperturbed camera, 60 Hz ticks.

Coordinate conventions and rules follow base_2d_aim (notices/Player-1.txt).
The cursor and target share the 1138 x 640 logical canvas. A left click
fires immediately. Holding the button checks cooldown before and after
each simulation tick. Reward for a hit includes the native precision term.
"""
import math

import jax
import jax.numpy as jnp


SIZE = (1138., 640.)
PANELS = ((.18, .36, .27, .54), (.5, .59, .27, .6), (.82, .4, .27, .55))
U = jnp.uint32


def _draw(state, n):
    # Browser Mulberry32 in float64 after unsigned integer mixing. Keep all
    # 32 bits when mapping to the native six-digit target identifier.
    draws = state + jnp.arange(1, n+1, dtype=U)*U(0x6d2b79f5)
    t = (draws ^ (draws >> U(15))) * (draws | U(1))
    t ^= t + (t ^ (t >> U(7))) * (t | U(61))
    dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    return draws, (t ^ (t >> U(14))).astype(dtype)/4294967296.


def _spawn(s):
    # Moving targets consume two extra draws before the bay selection.
    d = s["difficulty"]
    moving = d >= 2
    states, u = _draw(s["rng"], 7)
    lo = jnp.maximum(16, 38 - jnp.floor(3*d))
    hi = jnp.maximum(lo+2, 50 - jnp.floor(2*d))
    radius = lo+jnp.floor(u[0]*(hi-lo+1))
    velocity = (.8+.22*d)*jnp.array([1., .7])
    speed_cap = jnp.minimum(1., radius/(15*jnp.linalg.norm(velocity)))
    v = velocity * speed_cap * jnp.where(u[1:3] < .5, -1., 1.)
    idx = jnp.where(moving, 3, 1)
    bay = jnp.int32(jnp.floor(u[idx]*s["bays"].shape[0]))
    box = s["bays"][bay]
    target = box[:2] + radius+6 + jnp.floor(
        jax.lax.dynamic_slice_in_dim(u, idx+2, 2)*(box[2:]-2*(radius+6)))
    return dict(s, rng=states[idx+3], bay=bay, target=target, radius=radius,
                velocity=jnp.where(moving, v, 0.), age=jnp.int32(0),
                target_id=jnp.int32(100000+jnp.floor(u[idx+1]*899999)))


@jax.jit
def initial(seed, difficulty, panels=None, entity_seed=None):
    size = jnp.asarray(SIZE)
    panels = jnp.asarray(PANELS) if panels is None else panels
    states, u = _draw(jnp.where(seed == 0, U(0x6d2b79f5), seed), 2*panels.shape[0])
    span = size*panels[:, 2:]*(1.-jnp.array([.12, .13])*(1.-u.reshape((-1, 2))))
    extent = jnp.floor(span+.5)
    origin = jnp.floor(size*panels[:, :2]-.5*extent+.5)
    return _spawn(dict(rng=states[-1] if entity_seed is None else entity_seed,
                       difficulty=difficulty, cursor=size/2,
                       bays=jnp.concatenate([origin, extent], axis=1),
                       hits=jnp.int32(0), shots=jnp.int32(0), score=0., reward=0.,
                       ticks=jnp.int32(0), next_fire=jnp.int32(0),
                       terminated=False, truncated=False))


def _fire(s):
    r2 = jnp.sum((s["cursor"]-s["target"])**2)
    hit = r2 <= s["radius"]**2
    # Define the center subgradient of distance as zero.
    dist = jnp.where(r2 == 0., 0., jnp.sqrt(jnp.where(r2 == 0., 1., r2)))
    reward = jnp.where(hit, 1.+.1*(1.-dist/s["radius"]), 0.)
    updated = dict(s, hits=s["hits"]+hit, shots=s["shots"]+1,
                   score=s["score"]+reward, next_fire=s["ticks"]+6)
    return jax.lax.cond(hit, _spawn, lambda x: x, updated)


def move(cursor, delta):
    size = jnp.asarray(SIZE)
    return jnp.clip(cursor + delta*size/1000, 0., size)


@jax.jit
def advance(state, delta, click, ticks=12):
    """Pure transition, including wall reflection and hold cooldown."""
    cursor = move(state["cursor"], delta / state.get("zoom", 1.))
    held = click == 2
    fire = (click == 1) | (held & (state["ticks"] >= state["next_fire"]))
    start = jax.lax.cond(fire, _fire, lambda x: x, dict(state, cursor=cursor))

    def tick(_, s):
        box, pad = s["bays"][s["bay"]], s["radius"]+6
        pos = s["target"] + s["velocity"]
        clamped = jnp.clip(pos, box[:2]+pad, box[:2]+box[2:]-pad)
        v = jnp.where(pos == clamped, s["velocity"], -s["velocity"])
        s = dict(s, target=clamped, velocity=v, age=s["age"]+1, ticks=s["ticks"]+1)
        return jax.lax.cond(held & (s["ticks"] >= s["next_fire"]), _fire, lambda x: x, s)

    final = jax.lax.fori_loop(0, ticks, tick, start)
    return dict(final, reward=final["score"]-state["score"])


def reset(seed=42, difficulty=1):
    if not 1 <= difficulty <= 5 or not 0 <= seed < 2**32:
        raise ValueError("expected uint32 seed and difficulty in [1,5]")
    with jax.enable_x64():
        state = initial(U(seed), jnp.float64(difficulty))
        return jax.tree.map(lambda x: x.tolist(), state)


def scene_reset(layout_seed, entity_seed, difficulty, perturbed):
    """Separate the seeded layout draws from gallery target draws."""
    templates = (
        ((.15,.49,.20,.78), (.385,.6,.20,.55), (.62,.37,.20,.52), (.855,.54,.20,.73)),
        ((.25,.28,.39,.34), (.25,.73,.39,.34), (.74,.5,.41,.79)),
        ((.19,.28,.28,.36), (.19,.75,.28,.32), (.51,.49,.24,.63), (.83,.25,.25,.31), (.83,.7,.25,.39)),
    )
    panels = templates[layout_seed % 3] if perturbed else PANELS
    with jax.enable_x64():
        state = initial(U(layout_seed), jnp.float64(difficulty), jnp.asarray(panels), U(entity_seed))
        return jax.tree.map(lambda x: x.tolist(), state)


def arrays(state):
    # Browser JSON has only one number type. Recover the schema, even when
    # a score, coordinate or radius was serialized as an integer.
    types = dict.fromkeys(("ticks", "next_fire", "shots", "hits", "age", "bay", "target_id"), jnp.int32)
    types.update(rng=U, terminated=jnp.bool_, truncated=jnp.bool_)
    return {k: jnp.asarray(v, dtype=types.get(k, jnp.float64)) for k, v in state.items()}


def step(state, action, ticks=12):
    x, y, fire = action
    if not all(math.isfinite(a) and abs(a) <= 1000 for a in (x, y)) or fire not in (0, 1, 2):
        raise ValueError("expected relative dx, dy and 0 (release), 1 (click) or 2 (hold)")
    with jax.enable_x64():
        nxt = advance(arrays(state), jnp.array([x, y], dtype=jnp.float64), jnp.int32(fire), ticks)
        return jax.tree.map(lambda x: x.tolist(), nxt)
