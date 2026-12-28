"""Player-1 default aim rules. Angular units are radians, input is viewport fractions."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

GAIN = (.00196 * 822, -.00196 * 463)
U = jnp.uint32


class Aim(NamedTuple):
    rng: object
    center: object
    view: object
    target: object
    distance: object
    hits: object
    shots: object
    ticks: object


def uniform(state):
    # Mulberry32, same uint32 overflow as the browser's Math.imul.
    state = state + U(0x6d2b79f5)
    t = (state ^ (state >> U(15))) * (state | U(1))
    t ^= t + (t ^ (t >> U(7))) * (t | U(61))
    return state, (t ^ (t >> U(14))).astype(jnp.float32) / 4294967296.


def recovery(seed):
    salt = 2166136261
    for char in b"game_gym__scene":
        salt = ((salt ^ char) * 16777619) & 0xffffffff
    t = seed ^ U(salt)
    t = (t ^ (t >> U(16))) * U(0x21f0aaad)
    t = (t ^ (t >> U(15))) * U(0x735a2d97)
    t = t ^ (t >> U(15)) ^ U(0x7265636f)

    def draw(pair):
        r, a = uniform(pair[0])
        r, b = uniform(r)
        return r, jnp.sqrt(-2*jnp.log1p(-a)) * jnp.cos(2*jnp.pi*b)

    return jax.lax.while_loop(lambda pair: jnp.abs(pair[1]) > 3., draw, (t, 4.))[1] * (jnp.pi/4)


def spawn(rng, center):
    rng, x = uniform(rng)
    rng, y = uniform(rng)
    rng, d = uniform(rng)
    return rng, center + jnp.array([(x-.5)*1.32, (y-.5)*.52]), 4.8+2.3*d


def reset(seed, entity_seed=None):
    seed = U(seed)
    source = seed if entity_seed is None else U(entity_seed)
    rng, x = uniform(jnp.where(source == 0, U(0x6d2b79f5), source))
    rng, y = uniform(rng)
    center = jnp.array([(x-.5)*.45, (y-.5)*.16])
    rng, target, d = spawn(rng, center)
    return Aim(rng, center, center.at[0].add(recovery(seed)), target, d, 0, 0, 0)


def wrap(x):
    return jnp.arctan2(jnp.sin(x), jnp.cos(x))


def look(view, action, gain=1.):
    v = view + jnp.clip(action, -1., 1.) * jnp.asarray(GAIN) * gain
    return jnp.array([wrap(v[0]), jnp.clip(v[1], -1.1, 1.1)])


def error(target, view):
    d = target - view
    return d.at[0].set(wrap(d[0]))


def project(s, fov_offset=0.):
    """Pixel center and apparent radius on the 960 by 540 logical canvas."""
    yaw = s.target[0] - s.view[0]
    pitch = s.target[1]
    x = jnp.sin(yaw)*jnp.cos(pitch)
    y = jnp.maximum(-2.05/s.distance, jnp.sin(pitch))
    z = jnp.cos(yaw)*jnp.cos(pitch)
    c, sn = jnp.cos(s.view[1]), jnp.sin(s.view[1])
    depth = z*c + y*sn
    scale = 270 / jnp.tan(jnp.deg2rad(35.+fov_offset/2)) / jnp.maximum(depth, .001)
    return jnp.array([480 + x*scale, 270 - (y*c-z*sn)*scale,
                      jnp.where(depth > 0, .34*scale/s.distance, 0.)])


def step(s, action, click=True, hit_radius=.081, gain=1., ticks=12):
    view = look(s.view, action, gain)
    hit = click & jnp.all(jnp.abs(error(s.target, view)) <= hit_radius)
    rng, target, distance = spawn(s.rng, s.center)
    return Aim(jnp.where(hit, rng, s.rng), s.center, view, jnp.where(hit, target, s.target),
               jnp.where(hit, distance, s.distance), s.hits+hit, s.shots+jnp.int32(click), s.ticks+ticks)
