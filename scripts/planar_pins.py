"""Original-layout joint poses for the three pinned Kinetix stress cases."""

import argparse
import os
import subprocess
from math import cos, pi, sin
from pathlib import Path
from unittest.mock import patch

import numpy as np

from playgrad import overlaps
from playgrad.files import read, sha, write
from playgrad.physics import load
from playgrad.procedural import authored
from scripts import planar_supplement as supplement

ROOT = Path("reports/planar/pins")
PREVIOUS = supplement.PROBE / "summary.json"
GEARS = "l/gears"
ARMS = ("m/arm_up", "l/h15_swing_up")
LEAD = 0.08
SPEED = 1.5


def rotate(vec, theta):
    c, s = cos(theta), sin(theta)
    x, y = vec
    return np.array((c * x - s * y, s * x + c * y))


def tangent(vec, omega):
    x, y = vec
    return np.array((-omega * y, omega * x))


def rigid(scene, angle, speed):
    """Forward kinematics on each anchored tree using both local joint offsets."""
    s = scene["env_state"]
    bodies = s["polygon"] + s["circle"]
    known = {i for i, b in enumerate(bodies) if not b["inverse_mass"]}
    pending = [j for j in s["joint"] if j["active"]]
    if any(t["active"] for t in s["thruster"]):
        raise ValueError("Expected no thrusters")
    while pending:
        for j in pending:
            i, k = j["a_index"], j["b_index"]
            local_i, local_k = j["a_relative_pos"], j["b_relative_pos"]
            if i not in known:
                if k not in known:
                    continue
                i, k, local_i, local_k = k, i, local_k, local_i
            if k in known:
                raise ValueError("Expected anchored tree")
            parent, child = bodies[i], bodies[k]
            d = rotate(local_i, parent["rotation"])
            pivot = parent["position"] + d
            velocity = parent["velocity"] + tangent(d, parent["angular_velocity"])
            offset = rotate(local_k, angle[k])
            child.update(
                position=(pivot - offset).tolist(),
                rotation=angle[k],
                velocity=(velocity - tangent(offset, speed)).tolist(),
                angular_velocity=speed,
            )
            j["global_position"] = pivot.tolist()
            known.add(k)
            pending.remove(j)
            break
        else:
            raise ValueError("Missing fixed pin")
    return scene


def residual(scene):
    """Check actual float32 pose, relative angle bounds and pin velocity."""
    s = scene["env_state"]
    bodies = s["polygon"] + s["circle"]
    worst = {"distance": 0.0, "velocity": 0.0, "angle_violation": 0.0}
    for j in s["joint"]:
        if not j["active"]:
            continue
        ends = []
        for side in ("a", "b"):
            body = bodies[j[side + "_index"]]
            d = rotate(j[side + "_relative_pos"], body["rotation"])
            ends.append(
                (
                    body["position"] + d,
                    body["velocity"] + tangent(d, body["angular_velocity"]),
                    body["rotation"],
                )
            )
        (x, u, a), (y, v, b) = ends
        worst["distance"] = max(worst["distance"], float(np.linalg.norm(y - x)))
        worst["velocity"] = max(worst["velocity"], float(np.linalg.norm(v - u)))
        delta = b - a - j["rotation"]
        if j["is_fixed_joint"]:
            err = abs(delta)
        elif j["motor_has_joint_limits"]:
            err = max(j["min_rotation"] - delta, delta - j["max_rotation"])
        else:
            err = 0.0
        worst["angle_violation"] = max(worst["angle_violation"], err)
    return worst


def pose(name):
    """Leave fixed shapes intact. No trajectories or candidate scores enter the choice."""
    scene = load(name)
    p = supplement.Placement(scene)
    if name == GEARS:
        # Rotate the upper welded cross by 45 degrees, so that both
        # assemblies present diagonal teeth. Keep the falling ball as authored.
        angles = {
            i: b["rotation"] + (pi / 4 if i in p.group[8] else 0.0) for i, b in enumerate(p.bodies)
        }
        rigid(scene, angles, 0.0)
        method = {"upper_rotation_delta": pi / 4, "omega": 0.0}
    elif name in ARMS:
        # Straighten both links, then turn the assembly from horizontal to
        # upright. Bisect the first contact with the original circular goal.
        pair = next(pair for pair in p.pairs if np.prod([p.bodies[i]["role"] for i in pair]) == 2)

        def goal(theta):
            rigid(scene, {i: theta for i in p.dynamic}, 0.0)
            q = np.ravel([[*b["position"], b["rotation"]] for b in p.bodies])
            return overlaps.touching(p.level, q, *pair)

        lo, hi = pi / 2, pi
        if goal(lo) or not goal(hi):
            raise ValueError("No goal bracket")
        for _ in range(30):
            mid = (lo + hi) / 2
            if goal(mid):
                hi = mid
            else:
                lo = mid
        rigid(scene, {i: hi - LEAD for i in p.dynamic}, SPEED)
        method = {"pair": pair, "goal_boundary": hi, "start_angle": hi - LEAD, "omega": SPEED}
    else:
        raise ValueError(name)
    for i in p.dynamic:
        b = p.bodies[i]
        for k in ("position", "rotation", "velocity", "angular_velocity"):
            b[k] = np.float32(b[k]).tolist()
    for j in scene["env_state"]["joint"]:
        if j["active"]:
            j["global_position"] = np.float32(j["global_position"]).tolist()
    return scene, method


def plan(root):
    cases = read(PREVIOUS)
    specs = {}
    for name in cases["summary"]["fixed_pins"]:
        orig = load(name)
        edited, method = pose(name)
        start = supplement.Placement(edited)
        before = supplement.Placement(orig)
        if any(
            b != start.bodies[i] for i, b in enumerate(before.bodies) if i not in before.dynamic
        ):
            raise ValueError("Fixed layout changed")
        if any(overlaps.touching(start.level, start.pose.ravel(), *pair) for pair in start.pairs):
            raise ValueError("Expected separated start")
        if max(residual(edited).values()) > 1e-6:
            raise ValueError("Invalid joint")
        path = root / "scenes" / (name + ".json")
        authored.save(path, edited)
        specs[name] = {
            "target": cases["levels"][name]["target"],
            "method": method,
            "residual_original": residual(orig),
            "residual_probe": residual(edited),
            "ids": sorted(start.dynamic),
            "scene_sha256": sha(path),
            "source_sha256": cases["levels"][name]["source_sha256"],
        }
        print(name, specs[name], flush=True)
    write(root / "starts.json", specs)


def sources():
    return {**supplement.sources(), "scripts/planar_pins.py": sha("scripts/planar_pins.py")}


def compare(root):
    from playgrad.planar import PlanarLevel
    from scripts import kinetix_matrix as matrix

    specs = read(root / "starts.json")
    previous = read(PREVIOUS)
    hashes = sources()
    if not previous["sources"].items() <= hashes.items() or previous["thresholds"] != matrix.LIMITS:
        raise ValueError("Previous protocol changed")
    if set(specs) != set(previous["summary"]["fixed_pins"]):
        raise ValueError("Wrong panel")
    rows = {}
    repros = {}
    for name, spec in specs.items():
        scene = authored.load(supplement.checked_scene(root, name, spec))
        with patch.object(matrix, "Level", lambda key, scene=scene: PlanarLevel(key, scene=scene)):
            row, repro = matrix.analyze(name, root)
        if repro:
            repros[name] = repro
        files = {k: root / k / (name + ".npz") for k in ("native", "cpu")}
        for engine, path in files.items():
            with np.load(path, allow_pickle=False) as raw:
                valid = raw["valid"][: matrix.SHORT]
                hit = valid & raw["touched"][: matrix.SHORT]
                goal = valid & raw["success"][: matrix.SHORT]
                row[engine] = {
                    "first_touch": np.where(hit.any(1), hit.argmax(1) + 1, 0).tolist(),
                    "goal_decision": np.where(goal.any(1), goal.argmax(1) + 1, 0).tolist(),
                    "sha256": sha(path),
                }
        row.update(spec)
        rows[name] = row
        print(
            name, row["passes_measured_gates"], row["native"]["goal_decision"], row[spec["target"]]
        )
    if sources() != hashes:
        raise ValueError("Sources changed")
    summary = matrix.summarize(rows)
    summary.update(
        target_measured=sum(r[r["target"]] is not None for r in rows.values()),
        target_pass=sum(bool(r[r["target"]] and r[r["target"]]["passed"]) for r in rows.values()),
    )
    print(summary)
    write(
        root / "summary.json",
        {
            "summary": summary,
            "levels": rows,
            "sources": hashes,
            "prior": sha(PREVIOUS),
            "baseline": sha(supplement.BASE),
            "thresholds": matrix.LIMITS,
            "repros": repros,
            "backend": PlanarLevel.backend,
            "gpu_verified": False,
            "seed": matrix.SEED,
            "horizon": matrix.HORIZON,
            "scope": "Original fixed poses, edited dynamic starts. Zero denotes no contact or goal within horizon.",
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Fresh scratch directory under runs/")
    args = parser.parse_args()
    root = args.directory.resolve()
    if root.parent != Path("runs").resolve():
        parser.error("Use a fresh directory under runs/")
    root.mkdir(parents=True, exist_ok=False)
    plan(root)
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
    compare(root)


if __name__ == "__main__":
    main()
