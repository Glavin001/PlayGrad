"""Player-1 control geometry. The default math path requires no JAX import.

JAX paths differentiate only the named continuous quantities inside a fixed
episode and event branch. Keyboard and click decisions remain discrete.
"""

import math


def camera_delta(yaw, pitch, dx, dy, low, high, positive=False, xp=math):
    """Relative mouse coordinates are in thousandths of a viewport."""
    a = yaw + dx * 0.00196 * 0.822
    p = dy * 0.00196 * 0.463
    p = pitch + p if positive else pitch - p
    if xp is math:
        return math.atan2(math.sin(a), math.cos(a)), min(high, max(low, p))
    return xp.arctan2(xp.sin(a), xp.cos(a)), xp.clip(p, low, high)


def movement_delta(yaw, speed, forward, horizontal, xp=math):
    """One 60 Hz tick at fixed keyboard axes, before collision response."""
    c, s = xp.cos(yaw), xp.sin(yaw)
    return ((c * forward - s * horizontal) * speed / 60, (s * forward + c * horizontal) * speed / 60)


CAMERAS = {
    "base_3d_movement": (-1.05, 1.05, False),
    "base_3d_navigate_chase": (0.14, 0.61, True),
    "base_3d_duel": (-0.62, 0.68, False),
    "base_3d_duel_precision": (-0.62, 0.68, False),
    "base_3d_melee_arena": (0.22, 0.54, True),
    "base_3d_combat_arena": (-1.0, 0.9, False),
}
CURSORS = {"base_2d_ui_crafting": (1280, 720), "base_2d_aim_arena": (1138, 640)}


def camera_path(game, state, normalized, accepted=None, axes=None):
    """Camera state and optional navigation position along a recorded branch.

    For base_3d_movement only, accepted[t] is the number of successful
    translations in the real decision. The same displacement applies to
    each accepted tick. Recompute the branch after changing actions.
    """
    import jax
    import jax.numpy as xp

    if (accepted is None) != (axes is None) or (accepted is not None and game != "base_3d_movement"):
        raise ValueError("Translation requires recorded movement counts and axes")
    limits = CAMERAS[game]
    gain = state.get("control_response", {}).get("look_gain_scale", 1.0)
    speed = 6 * state.get("control_response", {}).get("move_scale", 1.0)
    start = xp.asarray([state["yaw"], state["pitch"], state["x"], state["z"]], normalized.dtype)

    def advance(scene, x):
        raw, count, keys = x
        yaw, pitch = camera_delta(*scene[:2], *(raw * 1000 * gain), *limits, xp=xp)
        pos = scene[2:]
        if accepted is not None:
            pos = pos + count * xp.stack(movement_delta(yaw - xp.pi / 2, speed, *keys, xp=xp))
        nxt = xp.concatenate((xp.stack((yaw, pitch)), pos))
        return nxt, nxt

    if accepted is None:
        inputs = normalized, xp.zeros(len(normalized)), xp.zeros_like(normalized)
    else:
        inputs = (
            normalized,
            jax.lax.stop_gradient(xp.asarray(accepted)),
            jax.lax.stop_gradient(xp.asarray(axes)),
        )
    return jax.lax.scan(advance, start, inputs)[1]


def cursor_path(game, state, normalized):
    """Continuous pointer before pixel rounding, slot selection or shooting."""
    import jax
    import jax.numpy as xp

    from .aim2d import SIZE, move

    pointer = "pointer" if game == "base_2d_ui_crafting" else "cursor"
    ratio = xp.asarray(CURSORS[game]) / xp.asarray(SIZE)
    initial = xp.asarray(state[pointer], normalized.dtype) / ratio

    def advance(p, delta):
        q = move(p, delta * 1000 / state.get("zoom", 1.0))
        return q, q * ratio

    return jax.lax.scan(advance, initial, normalized)[1]


def drive_path(start, analog):
    """Relaxed steering, throttle and brake. Stop before the road projection.

    One command per drive_delta physics tick. This is separate from native keys.
    """
    import jax
    import jax.numpy as xp

    from .threed.drive import drive_delta

    def advance(v, command):
        nxt = xp.stack(drive_delta(*v, *command, xp=xp))
        return nxt, nxt

    return jax.lax.scan(advance, xp.asarray(start, analog.dtype), analog)[1]


def gallery_path(state, normalized, clicks):
    """Original 2D target, reflection, precision bonus and respawn logic."""
    import jax

    from . import aim2d

    def decision(s, inputs):
        delta, click = inputs
        nxt = aim2d.advance(s, delta * 1000, click)
        return nxt, nxt

    return jax.lax.scan(decision, state, (normalized, clicks))[1]


def aim_path(state, normalized, clicks, hit_radius=0.081, gain=1.0):
    """Original 3D aim camera and native angular hit test."""
    import jax

    from . import aim

    def decision(s, inputs):
        delta, click = inputs
        nxt = aim.step(s, delta, click, hit_radius, gain)
        return nxt, nxt

    return jax.lax.scan(decision, state, (normalized, clicks))[1]
