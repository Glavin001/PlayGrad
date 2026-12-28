"""Prespecified open-loop protocol. Both interpreters consume identical float32 arrays."""
import hashlib
import numpy as np

from scripts.kinetix_matrix_cases import LONG, rng

STRATA = {"idle": (0, 1), "sweep": (1, 20), "constant": (20, 40), "pulse": (40, 60),
          "alternating": (60, 80), "random_blocks": (80, 100)}
HORIZON = 256
SEED = 91423


def schedules(name):
    gen = rng(name, SEED)
    scripts = np.zeros((LONG, HORIZON, 6), np.float32)
    for i, strength in enumerate(np.linspace(.1, 1., 19), 1):
        scripts[i, :, :4] = strength * (-1)**i
        scripts[i, :, 4:] = strength
    low = [-1.]*4+[0.]*2
    scripts[20:40] = gen.uniform(low, 1., (20, 1, 6))
    for i in range(40, 60):
        scripts[i, :4*(i-39)] = gen.uniform(low, 1.)
    for i in range(60, 80):
        freq = 3*(i-59)
        scripts[i] = gen.uniform(low, 1., (2, 6))[(np.arange(HORIZON)//freq) % 2]
    for i in range(80, 100):
        freq = (1, 4, 8, 16, 32)[i % 5]
        scripts[i] = gen.uniform(low, 1., (HORIZON//freq, 6))[np.arange(HORIZON)//freq]
    return scripts


def signature(actions):
    return hashlib.sha256(actions.tobytes()).hexdigest()
