"""Reproducible key ownership and permutation-insensitive scene leak checks."""
from hashlib import sha256
import json

# Reserve separate 24-bit ranges for every split and size. Prefix 0 is
# intentionally unused, since low-numbered seeds are common in smoke tests.
SPLITS = ("train", "dev", "heldout", "oracle", "blind")
STREAMS = ("generation", "control", "dynamics", "rendering", "network")


def seed_for(size, split, index, stream="generation"):
    if size not in ("s", "m", "l") or not 0 <= index < 2**24:
        raise ValueError("unknown size or out-of-range seed index")
    prefix = 1 + "sml".index(size) + 3 * (SPLITS.index(split) + len(SPLITS) * STREAMS.index(stream))
    return (prefix << 24) + index


def digest(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(payload.encode()).hexdigest()


def fingerprint(scene):
    """Hash active geometry, controls, roles and connectivity regardless of slot order.

    Treat scenes with identical content but different padding, time limits,
    transient solver fields or camera parameters as potential duplicates.
    Co-located identical bodies share a token, conservatively flagging ambiguous graphs.
    """
    state = scene["env_state"]
    ids = {}
    for kind in ("polygon", "circle"):
        for obj in state[kind]:
            if not obj["active"]:
                continue
            attrs = {k: obj[k] for k in ("position", "rotation", "velocity", "angular_velocity",
                     "density", "inverse_mass", "inverse_inertia", "friction", "restitution",
                     "collision_mode", "role")}
            attrs[kind] = obj["radius"] if kind == "circle" else obj["vertices"][:obj["n_vertices"]]
            ids[obj["id"]] = digest(attrs)

    def edges(kind, references):
        tokens = []
        for item in state[kind]:
            if not item["active"]:
                continue
            data = {k: v for k, v in item.items() if k not in (
                "id", "canonical_id", "active", "global_position", "acc_impulse", "acc_r_impulse")}
            if kind == "joint":
                data.setdefault("motor_auto", False)
            for k in references:
                data[k] = ids[item[k]]
            tokens.append(digest(data))
        return sorted(tokens)

    return digest([state["gravity"], sorted(ids.values()), edges("joint", ("a_index", "b_index")),
                   edges("thruster", ("object_index",))])


class Ownership:
    """Retain both seed and scene owners. Never silently drop a colliding draw."""

    def __init__(self):
        self.seeds = {}
        self.scenes = {}
        self.collisions = []

    def check(self, size, split, index, scene):
        seed = seed_for(size, split, index)
        key = fingerprint(scene)
        owner = dict(size=size, split=split, index=index, seed=seed)
        for table, field, value in ((self.seeds, "seed", seed), (self.scenes, "scene", key)):
            if value in table:
                self.collisions.append(dict(field=field, value=value, first=table[value], again=owner))
            else:
                table[value] = owner
        return key
