"""Authored Kinetix resets, independent of the original loader.

The normalized scene may be passed directly to Level(scene=...) or to list
sampling. This is a reset format, not a live physics checkpoint. The pinned
Kinetix importer ignores the top-level PlayGrad metadata. See notices/Kinetix.txt.
"""

import json
from copy import deepcopy
from math import comb
from pathlib import Path

from playgrad.files import sha, write
from playgrad.physics import normalize

from .partition import digest

VERSION = 1
BODIES = ("polygon", "circle")
EDGES = {"joint": ("a_index", "b_index"), "thruster": ("object_index",)}
KINDS = (*BODIES, *EDGES)
EMPTY_CONTACT = {
    "normal": [0.0, 0.0],
    "penetration": 0.0,
    "collision_point": [0.0, 0.0],
    "active": False,
    "acc_impulse_normal": 0.0,
    "acc_impulse_tangent": 0.0,
    "restitution_velocity_target": 0.0,
}


def _unique(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON key")
    if any(key.isdecimal() for key in value) and set(value) != {str(i) for i in range(len(value))}:
        raise ValueError("Numeric vector keys must be contiguous from zero")
    return value


def _capacities(fixed):
    p, c, walls = (fixed[k] for k in ("num_polygons", "num_circles", "num_static_fixated_polys"))
    if not 0 <= walls <= p or c < 0:
        raise ValueError("Invalid wall, circle or polygon capacity")
    # Two contacts per polygon pair, excluding the static wall pairs.
    return {
        "acc_rr_manifolds": 2 * (comb(p, 2) - comb(walls, 2)),
        "acc_cr_manifolds": c * p,
        "acc_cc_manifolds": comb(c, 2),
    }


def _index(idx, size, name):
    if type(idx) is not int or not 0 <= idx < size:
        raise ValueError(f"Invalid {name} slot {idx}")
    return idx


def _validate(scene):
    s, fixed = scene["env_state"], scene["static_env_params"]
    if len(s["gravity"]) != 2 or len(fixed["screen_dim"]) != 2 or scene["env_params"]["dt"] <= 0:
        raise ValueError("Expected XY gravity, screen dimensions and positive dt")
    bodies = s["polygon"] + s["circle"]
    ids = set()
    for kind in KINDS:
        for row in s[kind]:
            label = row["canonical_id"]
            if not isinstance(label, str) or not label or label in ids:
                raise ValueError(f"Duplicate or invalid canonical_id {label!r}")
            ids.add(label)
            if type(row["active"]) is not bool:
                raise ValueError(f"Expected an active flag on {label}")
            if kind in BODIES:
                if any(len(row[k]) != 2 for k in ("position", "velocity")):
                    raise ValueError(f"Expected XY pose and velocity on {label}")
                if len(row["vertices"]) != fixed["max_polygon_vertices"] or any(
                    len(v) != 2 for v in row["vertices"]
                ):
                    raise ValueError(f"Invalid vertex capacity on {label}")
                if row["active"] and (
                    row["inverse_mass"] < 0 or (row["inverse_mass"] and row["inverse_inertia"] <= 0)
                ):
                    raise ValueError(f"Invalid dynamic mass or inertia on {label}")
                if row["active"]:
                    _index(row["role"], scene["env_params"]["num_shape_roles"], "role")
                    if kind == "circle" and row["radius"] <= 0:
                        raise ValueError(f"Invalid radius on {label}")
                    if kind == "polygon" and not 3 <= row["n_vertices"] <= len(row["vertices"]):
                        raise ValueError(f"Invalid vertex count on {label}")
                continue
            anchors = ("a_relative_pos", "b_relative_pos") if kind == "joint" else ("relative_position",)
            if any(len(row[key]) != 2 for key in anchors):
                raise ValueError(f"Invalid local anchor on {label}")
            binding = "motor" if kind == "joint" else "thruster"
            # Two authored unicycles retain binding 3 on a disabled thruster.
            # Validate only enabled controls while preserving dormant values.
            if row["active"]:
                _index(row[binding + "_binding"], fixed["num_" + binding + "_bindings"], binding)
            for field in EDGES[kind]:
                b = bodies[_index(row[field], len(bodies), field)]
                if row["active"] and not b["active"]:
                    raise ValueError(f"{label} points to inactive body {b['canonical_id']}")
    for i, body in enumerate(bodies):
        if type(body["id"]) is not int or body["id"] != i:
            raise ValueError("Body slot drift. Use edit(order=...) to rearrange entities")
    if len(s["collision_matrix"]) != len(bodies) or any(
        len(row) != len(bodies) for row in s["collision_matrix"]
    ):
        raise ValueError("Invalid collision matrix")
    for k, n in _capacities(fixed).items():
        if len(s[k]) != n:
            raise ValueError(f"Incorrect {k} capacity")
    json.dumps(scene, allow_nan=False)


def prepare(data):
    """Copy native JSON, normalized Level.scene or generator output into version 1."""
    try:
        obj = normalize(data)
        meta = obj.pop("playgrad", {})
        if obj.get("version", VERSION) != VERSION or meta.get("version", VERSION) != VERSION:
            raise ValueError("Unsupported scene version")
        obj["version"] = VERSION
        s = obj["env_state"]
        fixed = obj["static_env_params"]
        if "motor_auto" in meta and len(meta["motor_auto"]) != len(s["joint"]):
            raise ValueError("Incorrect number of automatic motor flags")
        for kind in KINDS:
            if len(s[kind]) != fixed["num_" + kind + "s"]:
                raise ValueError(f"Incorrect {kind} capacity")
            labels = meta.get("canonical_ids", {}).get(kind)
            if labels is not None and len(labels) != len(s[kind]):
                raise ValueError("Incorrect ID count")
            for i, item in enumerate(s[kind]):
                item.setdefault("canonical_id", labels[i] if labels is not None else f"{kind}/{i}")
                if kind in BODIES:
                    item.setdefault("highlighted", False)
                if kind == "joint":
                    item.setdefault(
                        "motor_auto", meta["motor_auto"][i] if "motor_auto" in meta else False
                    )
        for i, body in enumerate(s["polygon"] + s["circle"]):
            body.setdefault("id", i)
        for k, n in _capacities(fixed).items():
            if k not in s:
                s[k] = [deepcopy(EMPTY_CONTACT) for _ in range(n)]
        _validate(obj)
        return obj
    except (KeyError, IndexError, TypeError, AttributeError) as exc:
        raise ValueError(f"Invalid Kinetix scene: {exc}") from exc


def load(path):
    """Read a public JSON file without requiring a named inventory entry."""
    return prepare(json.loads(Path(path).read_bytes(), object_pairs_hook=_unique))


def _flax(value):
    if isinstance(value, (tuple, list)):
        return {str(i): _flax(x) for i, x in enumerate(value)}
    if isinstance(value, dict):
        return {k: _flax(x) for k, x in value.items()}
    return value


def to_native(scene):
    """Kinetix's row lists and Flax numeric-key vectors plus stable ID metadata."""
    data = prepare(scene)
    data.pop("version")
    s = data["env_state"]
    ids = {kind: [item.pop("canonical_id") for item in s[kind]] for kind in KINDS}
    auto = [j.pop("motor_auto") for j in s["joint"]]
    for b in s["polygon"] + s["circle"]:
        b.pop("id")
    data["playgrad"] = {"version": VERSION, "canonical_ids": ids, "motor_auto": auto}
    for key in ("env_params", "static_env_params"):
        data[key] = _flax(data[key])
    contacts = _capacities(data["static_env_params"])
    for key, value in s.items():
        if key in KINDS or key in contacts:
            s[key] = [_flax(row) for row in value]
        else:
            s[key] = _flax(value)
    return data


def save(path, scene):
    write(path, to_native(scene))


def graph(scene):
    """Canonical graph, including inactive entities and both ends of every edge."""
    s = prepare(scene)["env_state"]
    labels = [b["canonical_id"] for b in s["polygon"] + s["circle"]]
    nodes = {}
    for kind in KINDS:
        for item in s[kind]:
            label = item.pop("canonical_id")
            item.pop("id", None)
            for key in EDGES.get(kind, ()):
                item[key] = labels[item[key]]
            nodes[label] = {"kind": kind, **item}
    return nodes


def edit(scene, changes=None, *, order=None):
    """Edit fields by canonical ID. Edge endpoints also take canonical IDs.

    The caller supplies consistent physical fields, including mass and inertia
    on size changes. The optional order maps a kind to every canonical ID in its
    desired slot order. The fixed wall prefix cannot move.
    """
    obj = prepare(scene)
    s, fixed = obj["env_state"], obj["static_env_params"]
    nodes = graph(obj)
    order = order or {}
    if set(order) - set(KINDS):
        raise ValueError("Unknown ordering group")
    reconnect = False
    for label, updates in (changes or {}).items():
        if label not in nodes or "kind" in updates or set(updates) - nodes[label].keys():
            raise ValueError(f"Unknown object or field on {label}")
        if nodes[label]["kind"] == "joint" and set(updates) & {"active", *EDGES["joint"]}:
            reconnect = True
        nodes[label].update(deepcopy(updates))
    for kind in KINDS:
        old = [item["canonical_id"] for item in s[kind]]
        new = list(order.get(kind, old))
        if sorted(new) != sorted(old):
            raise ValueError("Order must be a permutation of all slots in its group")
        prefix = fixed["num_static_fixated_polys"] if kind == "polygon" else 0
        if old[:prefix] != new[:prefix]:
            raise ValueError("Wall slots must remain fixed")
        s[kind] = []
        for k in new:
            row = nodes[k]
            row.pop("kind")
            s[kind].append(dict(row, canonical_id=k))
    bodies = s["polygon"] + s["circle"]
    slots = {b["canonical_id"]: i for i, b in enumerate(bodies)}
    for i, b in enumerate(bodies):
        b["id"] = i
    for kind, keys in EDGES.items():
        for item in s[kind]:
            for key in keys:
                if item[key] not in slots:
                    raise ValueError(f"Unknown body reference {item[key]}")
                item[key] = slots[item[key]]
    if order or reconnect:
        if any(m != EMPTY_CONTACT for k in _capacities(fixed) for m in s[k]):
            raise ValueError("Cannot change topology on a warm-started contact cache")
        if reconnect:
            from playgrad.levels import collision_groups

            groups = collision_groups(bodies, [j for j in s["joint"] if j["active"]])
            s["collision_matrix"] = [[a != b for a in groups] for b in groups]
        else:
            old = prepare(scene)["env_state"]
            ids = {b["canonical_id"]: b["id"] for b in old["polygon"] + old["circle"]}
            p = [ids[b["canonical_id"]] for b in bodies]
            s["collision_matrix"] = [[old["collision_matrix"][a][b] for b in p] for a in p]
    return prepare(obj)


def bundle(directory, source, scene=None):
    """Archive exact author bytes alongside the normalized scene and exported reset."""
    root = Path(directory)
    raw = Path(source).read_bytes()
    original = prepare(json.loads(raw, object_pairs_hook=_unique))
    edited = original if scene is None else prepare(scene)
    root.mkdir(parents=True, exist_ok=False)
    (root / "source.json").write_bytes(raw)
    write(root / "scene.json", edited)
    save(root / "native.json", edited)
    files = {k: sha(root / k) for k in ("source.json", "scene.json", "native.json")}
    manifest = {
        "version": VERSION,
        "files": files,
        "source_graph": digest(graph(original)),
        "graph": digest(graph(edited)),
    }
    write(root / "manifest.json", manifest)
    return manifest


def restore(directory):
    root = Path(directory)
    meta = json.loads((root / "manifest.json").read_bytes())
    files = {k: sha(root / k) for k in ("source.json", "scene.json", "native.json")}
    if meta["version"] != VERSION or files != meta["files"]:
        raise ValueError("Invalid authored bundle version or file digest")
    scene = load(root / "scene.json")
    if (
        scene != load(root / "native.json")
        or digest(graph(scene)) != meta["graph"]
        or digest(graph(load(root / "source.json"))) != meta["source_graph"]
    ):
        raise ValueError("Authored scene roundtrip mismatch")
    return scene


def main():
    """Archive an external authored file, optionally applying a canonical patch."""
    import argparse

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("directory", type=Path, help="new output directory")
    parser.add_argument("--patch", type=Path, help="JSON containing changes and/or order")
    args = parser.parse_args()
    scene = load(args.source)
    if args.patch:
        patch = json.loads(args.patch.read_bytes(), object_pairs_hook=_unique)
        if set(patch) - {"changes", "order"}:
            parser.error("Expected changes or order")
        scene = edit(scene, **patch)
    manifest = bundle(args.directory, args.source, scene)
    if restore(args.directory) != scene:
        raise ValueError("Export changed the normalized scene")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
