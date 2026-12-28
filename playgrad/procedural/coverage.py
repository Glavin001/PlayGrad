"""Fixed bins and empirical distances for the Kinetix generator comparison."""
from collections import Counter
from itertools import combinations
import math

import numpy as np


CATEGORICAL = ("polygon", "circle", "joint", "thruster", "fixed", "graph", "bindings", "roles")
CONTINUOUS = ("gravity", "goal_distance")


def describe(scene):
    data = scene["env_state"]
    active = {kind: [r for r in data[kind] if r["active"]]
              for kind in ("polygon", "circle", "joint", "thruster")}
    shapes = active["polygon"] + active["circle"]
    graph = {b["id"]: 0 for b in shapes}
    bindings = set()
    for j in active["joint"]:
        graph[j["a_index"]] += 1
        graph[j["b_index"]] += 1
        if j["motor_on"] and not j["is_fixed_joint"] and not j.get("motor_auto", False):
            bindings.add(j["motor_binding"])
    for t in active["thruster"]:
        bindings.add(scene["static_env_params"]["num_motor_bindings"] + t["thruster_binding"])
    roles = Counter(b["role"] for b in shapes)
    distances = [math.dist(a["position"], b["position"]) for a, b in combinations(shapes, 2)
                 if a["role"] * b["role"] == 2]
    return {
        **{k: len(rows) for k, rows in active.items()},
        "fixed": sum(b["inverse_mass"] == 0 for b in shapes),
        "graph": ",".join(map(str, sorted(d for d in graph.values() if d))) or "none",
        "bindings": ",".join(map(str, sorted(bindings))) or "none",
        "roles": ",".join(str(roles[i]) for i in range(4)),
        "gravity": math.hypot(*data["gravity"]),
        "goal_distance": sum(distances),
        "degenerate": [k for k, condition in {
            "missing_goal_pair": not distances, "no_binding": not bindings,
            "no_moving_shape": not any(b["inverse_mass"] for b in shapes),
            "coincident_goal": 0 in distances}.items() if condition],
    }


def compare(a, b):
    if not a or not b:
        raise ValueError("empty distribution")
    rows = {}
    for k in CATEGORICAL:
        x, y = (Counter(str(r[k]) for r in sample) for sample in (a, b))
        tv = sum(abs(x[i] / len(a) - y[i] / len(b)) for i in sorted(x.keys() | y.keys())) / 2
        rows[k] = dict(tv=tv, passed=tv <= .05, port=x, original=y)
    for k in CONTINUOUS:
        x, y = (np.sort([r[k] for r in sample]) for sample in (a, b))
        at = np.unique(np.r_[x, y])
        diff = abs(np.searchsorted(x, at, "right") / len(x) - np.searchsorted(y, at, "right") / len(y))
        ks = float(diff.max())
        rows[k] = dict(ks=ks, passed=ks <= .05, max_at=float(at[diff.argmax()]),
                       port=np.quantile(x, [0, .01, .5, .99, 1]).tolist(),
                       original=np.quantile(y, [0, .01, .5, .99, 1]).tolist())
    return dict(passed=all(item["passed"] for item in rows.values()), features=rows,
                degenerate=[Counter(why for row in sample for why in row["degenerate"]) for sample in (a, b)])


def raw(scene):
    """Compare the serialized simulator reset, ignoring local canonical IDs."""
    from .partition import digest

    data = dict(scene["env_state"])
    for k in ("polygon", "circle", "joint", "thruster"):
        data[k] = [{name: val for name, val in item.items() if name != "canonical_id"}
                   for item in data[k]]
    return digest(dict(scene, env_state=data))
