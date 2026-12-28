"""Authored Kinetix example. Swing a four-bar linkage into the fixed goal."""

import math

import numpy as np

from . import authored, sample


def build():
    """Use an empty large preset. No named level geometry or actions are copied."""
    blank = sample("empty", size="l", seed=105)[0]
    changes = {}
    centers = [(1.75, 1.75), (1.0, 1.25), (1.75, 0.75), (2.5, 1.25)]
    for i, center in enumerate(centers):
        w, h = (0.75, 0.0625) if i % 2 == 0 else (0.0625, 0.5)
        mass = 4 * w * h
        changes[f"polygon/{4 + i}"] = {
            "active": True,
            "position": list(center),
            "role": int(i == 3),
            "vertices": [[w, h], [w, -h], [-w, -h], [-w, h]],
            "inverse_mass": float(np.float32(1 / mass)) if i else 0.0,
            "inverse_inertia": float(np.float32(3 / (mass * (w * w + h * h)))) if i else 0.0,
        }
    # Shared motors at both fixed pivots. The bottom two hinges are passive.
    pivots = [(0, 1, 1.0, 1.75), (1, 2, 1.0, 0.75), (2, 3, 2.5, 0.75), (0, 3, 2.5, 1.75)]
    for j, (a, b, x, y) in enumerate(pivots):
        changes[f"joint/{j}"] = {
            "active": True,
            "a_index": f"polygon/{a + 4}",
            "b_index": f"polygon/{b + 4}",
            "a_relative_pos": [x - centers[a][0], y - centers[a][1]],
            "b_relative_pos": [x - centers[b][0], y - centers[b][1]],
            "global_position": [x, y],
            "motor_on": a == 0,
            "motor_speed": 0.625,
            "motor_power": 0.25,
            "motor_binding": 0,
            "motor_has_joint_limits": j == 0,
            "min_rotation": -0.5,
            "max_rotation": 0.5,
        }
    # Three unpowered balls on the floor transfer momentum on a separate track.
    radius = 0.125
    mass = math.pi * radius**2
    for j in range(4):
        changes[f"circle/{j}"] = {
            "active": True,
            "position": [2.875, 0.875] if not j else [3.25 + j * 0.25390625, 0.53125],
            "role": 2 if not j else 0,
            "velocity": [float(j == 1), 0.0],
            "radius": radius,
            "inverse_mass": float(np.float32(1 / mass)) if j else 0.0,
            "inverse_inertia": float(np.float32(2 / (mass * radius**2))) if j else 0.0,
        }
    return authored.edit(blank, changes)


def trace(scene, control):
    from playgrad.levels import Level, anchor_error

    level = Level("linkage", scene=scene)
    state = level.reset()
    contacts = set()
    error = peak = 0.0
    for _ in range(24):
        state = level.step(state, [control, 0.0, 0.0, 0.0, 0.0, 0.0])
        contacts.update(tuple(sorted(pair)) for pair in state["contacts"])
        q = np.asarray(state["q"])
        peak = max(peak, abs(float(q[2])))
        error = max(error, anchor_error(level, q))
        if state["terminated"] or state["truncated"]:
            break
    return {
        "steps": state["step"],
        "event": state["event"],
        "score": state["score"],
        "max_anchor_error": error,
        "peak_abs_angle": peak,
        "contacts": sorted(contacts),
    }
