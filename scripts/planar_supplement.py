"""Separate adjusted-start stress cases for missing planar motion regimes."""

import argparse
import os
import subprocess
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from playgrad import overlaps
from playgrad.files import read, sha, write
from playgrad.physics import load
from playgrad.procedural import authored

BASE = Path("reports/planar/short.json")
PROBE = Path("reports/planar/supplement")
WALL_COUNT = 4
GAP = 0.035  # clearance checked along eight axes
IMPACT = 0.003  # displacement past first touch, in scene units


def missing():
    return {
        name: label
        for name, row in read(BASE)["levels"].items()
        for label in ("smooth", "contact")
        if row[label] is None
    }


def directions(n):
    # Start upwards. Retain exact zeros along axis-aligned translations.
    angle = np.arange(n) * 2 * np.pi / n
    return np.round(np.column_stack((np.sin(angle), np.cos(angle))), 12)


class Placement:
    """Select translations from geometry alone, before either engine runs."""

    def __init__(self, scene):
        from playgrad.levels import collision_groups

        s = scene["env_state"]
        self.bodies = bodies = s["polygon"] + s["circle"]
        self.level = SimpleNamespace(
            bodies=bodies,
            slots={i: i for i in range(len(bodies))},
            fixed=scene["static_env_params"],
        )
        assert self.level.fixed["num_static_fixated_polys"] == WALL_COUNT
        slots = [i for i, b in enumerate(bodies) if b["active"]]
        self.dynamic = {i for i in slots if bodies[i]["inverse_mass"]}
        groups = collision_groups(bodies, [j for j in s["joint"] if j["active"]])
        self.group = {i: tuple(j for j in slots if groups[i] == groups[j]) for i in slots}
        self.movable = sorted(
            {self.group[i] for i in self.dynamic if min(self.group[i]) >= WALL_COUNT}
        )
        self.pairs = []
        for i, j in combinations(slots, 2):
            modes = bodies[i]["collision_mode"], bodies[j]["collision_mode"]
            if (
                groups[i] != groups[j]
                and (0 not in modes or 2 in modes)
                and self.dynamic.intersection((i, j))
            ):
                self.pairs.append((i, j))
        self.pose = np.array([[*b["position"], b["rotation"]] for b in bodies])

    def crossing(self, group, offset):
        """Physical pairs crossing a component boundary at each offset."""
        pose = np.broadcast_to(self.pose, (*offset.shape[:-1], *self.pose.shape)).copy()
        pose[..., list(group), :2] += offset[..., None, :]
        return {
            pair: overlaps.touching(self.level, pose.reshape(*offset.shape[:-1], -1), *pair)
            for pair in self.pairs
            if (pair[0] in group) != (pair[1] in group)
        }

    def near(self, group, offset):
        probes = np.vstack(([0.0, 0.0], directions(8) * GAP))
        hits = self.crossing(group, offset[..., None, :] + probes)
        return {p: hit.any(-1) for p, hit in hits.items()}

    def separate(self):
        # Resolve a crowd of resting bodies one assembly at a time. A moved
        # assembly must clear all others. Choose the shortest free ray, with
        # pinned groups considered only after unpinned alternatives.
        moves = []
        while True:
            blocked = [g for g in self.movable if any(self.near(g, np.zeros(2)).values())]
            if not blocked:
                return moves
            choices = []
            grid = (np.arange(1, 81)[:, None, None] * 0.025 * directions(16)).reshape(-1, 2)
            for g in blocked:
                blocked_mask = np.logical_or.reduce(list(self.near(g, grid).values()))
                free = np.flatnonzero(~blocked_mask)
                if len(free):
                    choices.append((not set(g) <= self.dynamic, int(free[0]), g))
            if not choices or len(moves) > len(self.movable):
                raise ValueError("No clear assembly placement")
            _, idx, g = min(choices)
            self.pose[list(g), :2] += grid[idx]
            moves.append(self.record(g, grid[idx], np.zeros(2)))

    def touch(self):
        # Find first neutral impact along each ray. Do not force a scoring
        # overlap or put a free body on the far side of a wall.
        unit = directions(16)
        grid = np.arange(1, 151)[:, None, None] * 0.025 * unit
        choices = []
        for g in self.movable:
            hits = self.crossing(g, grid)
            any_hit = np.logical_or.reduce(list(hits.values()))
            scoring = np.zeros_like(any_hit)
            for (i, j), hit in hits.items():
                if self.bodies[i]["role"] * self.bodies[j]["role"] in (2, 3):
                    scoring |= hit
            for ray in range(len(unit)):
                if not any_hit[:, ray].any():
                    continue
                first = int(any_hit[:, ray].argmax())
                if not scoring[first, ray]:
                    choices.append((not set(g) <= self.dynamic, first, ray, g))
        if not choices:
            raise ValueError("No non-scoring contact on search rays")
        anchored, first, ray, g = min(choices)
        direction = unit[ray]
        lo, hi = 0.025 * first, 0.025 * (first + 1)
        for _ in range(14):
            mid = (lo + hi) / 2
            if any(self.crossing(g, mid * direction).values()):
                hi = mid
            else:
                lo = mid
        change = (hi + IMPACT) * direction
        velocity = np.zeros(2) if anchored else direction * 0.25
        return [self.record(g, change, velocity)]

    def record(self, g, delta, dv):
        return {
            "ids": list(g),
            "fixed": sorted(set(g) - self.dynamic),
            "translate": delta.tolist(),
            "dv": dv.tolist(),
        }


def adjust(scene, moves):
    """Translate full components and their cached world anchors, never local offsets."""
    s = scene["env_state"]
    bodies = s["polygon"] + s["circle"]

    def shift(obj, key, delta):
        obj[key] = np.float32(np.asarray(obj[key]) + delta).tolist()

    for move in moves:
        ids = move["ids"]
        for i in ids:
            shift(bodies[i], "position", move["translate"])
            if bodies[i]["inverse_mass"]:
                shift(bodies[i], "velocity", move["dv"])
        for joint in s["joint"]:
            if joint["active"] and joint["a_index"] in ids:
                assert joint["b_index"] in ids
                shift(joint, "global_position", move["translate"])
        for thr in s["thruster"]:
            if thr["active"] and thr["object_index"] in ids:
                shift(thr, "global_position", move["translate"])
    return scene


def plan(root):
    specs = {}
    for name, label in missing().items():
        scene = load(name)
        p = Placement(scene)
        moves = p.separate() if label == "smooth" else p.touch()
        scene = adjust(scene, moves)
        probe = Placement(scene)
        q = probe.pose.ravel()
        hits = [(i, j) for i, j in probe.pairs if overlaps.touching(probe.level, q, i, j)]
        print(
            name,
            label,
            [(r["ids"], np.round(r["translate"], 3).tolist()) for r in moves],
            hits,
            flush=True,
        )
        if not moves or bool(hits) != (label == "contact"):
            raise ValueError(name)
        path = root / "scenes" / (name + ".json")
        authored.save(path, scene)
        specs[name] = {
            "target": label,
            "moves": moves,
            "geometry_at_reset": hits,
            "scene_sha256": sha(path),
            "source_sha256": sha(Path("upstream/Kinetix/kinetix/levels") / (name + ".json")),
        }
    write(root / "starts.json", specs)


def checked_scene(root, name, spec):
    path = root / "scenes" / (name + ".json")
    if sha(path) != spec["scene_sha256"]:
        raise ValueError("Edited start " + name)
    if spec["source_sha256"] != sha(Path("upstream/Kinetix/kinetix/levels") / (name + ".json")):
        raise ValueError("Original scene changed " + name)
    return path


def reference(root):
    """In the upstream interpreter, redirect only the reset file and overlap helper."""
    from kinetix.util.saving import load_from_json_file

    from reference import kinetix_matrix as native

    for name, spec in read(root / "starts.json").items():
        path = checked_scene(root, name, spec)
        with (
            patch.object(
                native,
                "load_from_json_file",
                lambda _, path=path: load_from_json_file(str(path.resolve())),
            ),
            patch.object(native, "load", lambda _, path=path: authored.load(path)),
        ):
            native.run(name, root / "native" / (name + ".npz"))


def sources():
    files = [
        *read(BASE)["sources"],
        "playgrad/overlaps.py",
        "playgrad/procedural/authored.py",
        "reference/kinetix_matrix.py",
        "scripts/kinetix_matrix_cases.py",
        "scripts/planar_supplement.py",
    ]
    return {path: sha(path) for path in files}


def compare(root):
    from playgrad.planar import PlanarLevel
    from scripts import kinetix_matrix as matrix

    specs = read(root / "starts.json")
    hashes = sources()
    baseline = read(BASE)
    if {k: r["target"] for k, r in specs.items()} != missing():
        raise ValueError("Wrong panel")
    if baseline["thresholds"] != matrix.LIMITS or baseline["schedule"] != sha(
        "scripts/kinetix_matrix_cases.py"
    ):
        raise ValueError("Baseline protocol changed")
    rows = {}
    failures = {}
    for name, spec in specs.items():
        scene = authored.load(checked_scene(root, name, spec))
        # Keep the source name as the action RNG key. The only substituted
        # dependency of analyze() is its factory for the adjusted reset.
        with patch.object(matrix, "Level", lambda key, scene=scene: PlanarLevel(key, scene=scene)):
            row, repro = matrix.analyze(name, root)
        ids = [
            b["id"]
            for kind in authored.BODIES
            for b in scene["env_state"][kind]
            if b["active"] and b["inverse_mass"]
        ]
        files = {k: root / k / (name + ".npz") for k in ("native", "cpu")}
        with (
            np.load(files["native"], allow_pickle=False) as native,
            np.load(files["cpu"], allow_pickle=False) as cpu,
        ):
            valid = (native["valid"] & cpu["valid"])[: matrix.SHORT]
            disagreement = np.argwhere(
                valid & (native["touched"][: matrix.SHORT] != cpu["touched"][: matrix.SHORT])
            )
            diff = np.abs(native["reward"][: matrix.SHORT] - cpu["reward"][: matrix.SHORT])
            reward_max = float(diff[valid].max())
            first_touch = {
                k: int(data["touched"][: matrix.SHORT, 0].sum())
                for k, data in (("native", native), ("cpu", cpu))
            }
        row.update(
            spec,
            ids=ids,
            raw={k: sha(path) for k, path in files.items()},
            first_touch=first_touch,
            touch_disagreements=disagreement.tolist(),
            reward_max=reward_max,
        )
        rows[name] = row
        group = row[spec["target"]]
        print(
            name,
            spec["target"],
            group and group["decisions"],
            row["passes_measured_gates"],
            flush=True,
        )
        if repro:
            failures[name] = repro
    if sources() != hashes:
        raise RuntimeError("Source changed during scoring")
    if any(hashes[k] != v for k, v in read(BASE)["sources"].items()):
        raise RuntimeError("Baseline is from another revision")
    summary = matrix.summarize(rows)
    summary.update(
        target_measured=sum(r[r["target"]] is not None for r in rows.values()),
        target_pass=sum(bool(r[r["target"]] and r[r["target"]]["passed"]) for r in rows.values()),
        fixed_pins=[n for n, r in rows.items() if any(m["fixed"] for m in r["moves"])],
        touch_disagreements=sum(len(r["touch_disagreements"]) for r in rows.values()),
        reward_max=max(r["reward_max"] for r in rows.values()),
    )
    print(summary)
    write(
        root / "summary.json",
        {
            "backend": PlanarLevel.backend,
            "baseline": sha(BASE),
            "sources": hashes,
            "summary": summary,
            "levels": rows,
            "repros": failures,
            "thresholds": matrix.LIMITS,
            "schedule": baseline["schedule"],
            "seed": matrix.SEED,
            "horizon": matrix.HORIZON,
            "traces_per_level": matrix.SHORT,
            "scope": "Supplemental adjusted resets only. No original-start result is superseded.",
            "gpu_verified": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Fresh scratch directory under runs/")
    parser.add_argument("--phase", choices=("plan", "native", "compare", "all"), default="all")
    args = parser.parse_args()
    root = args.root.resolve()
    if root.parent != Path("runs").resolve() or root.name in ("kinetix-matrix", "planar-matrix"):
        parser.error("Use a separate scratch directory in runs/")
    if args.phase in ("plan", "all"):
        root.mkdir(parents=True, exist_ok=False)
        plan(root)
    if args.phase == "native":
        reference(root)
    elif args.phase == "all":
        subprocess.run(
            [
                ".venv-kinetix/bin/python",
                "-m",
                "scripts.planar_supplement",
                str(root),
                "--phase",
                "native",
            ],
            env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Kinetix"},
            check=True,
        )
    if args.phase in ("compare", "all"):
        compare(root)


if __name__ == "__main__":
    main()
