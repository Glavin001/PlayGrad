"""Frozen continuous action schedules shared verbatim by both interpreters."""
import hashlib
import numpy as np

SHORT = 32
HORIZON = 8
SEED = 61857
LONG = 100
FIELDS = ("position", "angle", "velocity", "angular_velocity")


def rng(name, seed=SEED):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}/{name}".encode()).digest()[:8], "little"))


def short(name):
    """32 full traces plus separate time-limit and forced initial contact controls."""
    a = np.zeros((SHORT+2, HORIZON, 6), np.float32)
    a[1] = [.6, -.8, .3, -1., .45, 1.]
    a[2] = [-1., 1., -1., 1., 1., 0.]
    a[3, ::2] = 1.
    a[3, 1::2] = [-1., -1., -1., -1., 0., 0.]
    for i in range(6):
        a[4+i, :4, i] = 1.
        a[10+i, :, i] = -.8 if i < 4 else .8
    a[16:SHORT] = rng(name).uniform([-1.]*4+[0.]*2, 1., (SHORT-16, HORIZON, 6))
    return a


def overlap(scene):
    """Move one dynamic scoring body just inside the other for a separate boundary check."""
    items = scene["env_state"]["polygon"]+scene["env_state"]["circle"]
    for i, a in enumerate(items):
        if a["active"] and a["inverse_mass"]:
            for b in items:
                if b["active"] and a["role"]*b["role"] == 2:
                    return i, np.array([b["position"][0]+.01, b["position"][1]], np.float32)
    raise ValueError("No dynamic scoring pair")
