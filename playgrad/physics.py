"""Source normalization and public Kinetix model factories."""
from pathlib import Path

from playgrad.files import read
from playgrad.gravity import SAVED

LEVEL = "s/h4_thrust_aim"
COLORS = ["#47556b", "#32cb94", "#4e9aff", "#ff655e"]


def normalize(value):
    if isinstance(value, list):
        return [normalize(x) for x in value]
    if isinstance(value, dict):
        if "0" in value:
            return [normalize(value[str(i)]) for i in range(len(value))]
        return {k: normalize(v) for k, v in value.items()}
    return value


def load(level=LEVEL):
    if level not in read("locks/inventory.json")["kinetix"]:
        raise ValueError(level)
    scene = normalize(read(Path("upstream/Kinetix/kinetix/levels") / (level+".json")))
    s = scene["env_state"]
    if level in SAVED:
        s["gravity"] = [0., SAVED[level]]  # the files say 9.81
    for idx, body in enumerate(s["polygon"] + s["circle"]):
        body["id"] = idx
    return scene


def vector(*v):
    return " ".join(map(str, v))


def event(roles):
    products = {a*b for a, b in roles}
    return -1 if 3 in products else int(2 in products)


def Thrust():
    from .levels import ThrustLevel
    return ThrustLevel(LEVEL)


def xml(scene):
    from .levels import Level
    return Level(LEVEL, scene=scene).xml
