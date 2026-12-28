"""Original Kinetix's level loader, with the authors' gravity where Kinetix lost it (playgrad/gravity.py). Import the loaders from here.

Importing this also corrects the loader inside Kinetix, so its own PPO trains and is scored on the same levels. Nothing else is changed.
"""
from pathlib import Path

import jax.numpy as jnp
import kinetix.util
from kinetix.util import saving

from playgrad.gravity import SAVED

unchanged = saving.load_from_json_file


def load_from_json_file(filename):
    state, fixed, params = unchanged(filename)
    p = Path(filename)
    name = f"{p.parent.name}/{p.name.removesuffix('.json')}"
    if name in SAVED:
        state = state.replace(gravity=jnp.array([0., SAVED[name]], state.gravity.dtype))
    return state, fixed, params


saving.load_from_json_file = kinetix.util.load_from_json_file = load_from_json_file
load_evaluation_levels = saving.load_evaluation_levels  # looks the loader up in its module at each call
