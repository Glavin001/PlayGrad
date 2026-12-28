"""Verify a completed source-layer sensor receipt and compare its RGB with original Kinetix."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image

from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts import sensor_alignment as audit
from scripts.ray_layers import H9, ROOT, source_replay
from scripts.render_metrics import ROLES
from scripts.sensor_alignment import require

LOCK = Path("reports/ray-layers/layers.json")


def receipt(directory):
    meta = read(directory / "receipt.json")
    require(
        meta.get("status") == "completed"
        and meta.get("protocol_violation") is False
        and meta.get("returncode") == 0
        and meta.get("gpu") == "L4"
        and 0 < meta["seconds"] <= 600,
        "missing successful in-budget L4 receipt",
    )
    for file in ("evaluation.json", "terminal.json", "frames.npz"):
        require(
            meta["hashes"].get(file) == sha(directory / file),
            "receipt file mismatch: " + file,
        )
    terminal = read(directory / "terminal.json")
    require(
        terminal.get("status") == "completed"
        and terminal.get("returncode") == 0
        and 0 < terminal["elapsed_seconds"] <= 575,
        "unsuccessful terminal record",
    )
    score = read(directory / "evaluation.json")
    require(
        score.get("backend") == "nabla_cuda"
        and score.get("device") == "NVIDIA L4"
        and score.get("engine") == "1.1.0"
        and score.get("source_layers") is True
        and score["frames"] == 666
        and score["frames_sha256"] == meta["hashes"]["frames.npz"],
        "not a complete source-layer device evaluation",
    )
    return score


def plan_for(plan, score, lock):
    spec = plan["official"]
    files = plan["files"]
    (job,) = plan["jobs"]
    require(
        job["engine"] == "candidate"
        and job["check"] == "sensor-layers"
        and job["task"] == "kinetix-74"
        and job["gpu"] == "L4"
        and plan["source_sha256"]
        == sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        "incorrect reservation or file manifest",
    )
    encoded = (
        json.dumps(spec, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    require(
        spec["check"] == "sensor-layers"
        and spec["task"] == "kinetix-74"
        and spec["gpu"] == "L4"
        and spec["source_layers"] is True
        and spec["frames"] == 666
        and spec["audit"] == sha(LOCK)
        and spec["expected"] == lock["source_layers_rgb_sha256"]
        and spec["engine_py"] == lock["sha256"]["playgrad/engine.py"]
        and files["official.json"] == score["official"] == sha256(encoded).hexdigest()
        and files["playgrad/engine.py"] == score["engine_py"] == spec["engine_py"]
        and files["scripts/gpu_worker.py"] == score["worker"]
        and files["scenes.json"] == spec["scenes"]
        and files["poses.npz"] == spec["poses"] == score["poses"]
        and spec["sha256"] == score["cache"],
        "camera plan or implementation mismatch",
    )
    return spec


def checked_frame(frame, expected):
    require(
        frame.dtype == np.uint8
        and frame.shape == (9, 125, 125, 3)
        and sha256(frame.tobytes()).hexdigest() == expected,
        "invalid device frames or digest",
    )
    return frame


def measure(directory, score, spec, lock):
    """Measure a frame payload without creating a device receipt or writing any evidence."""
    levels = audit.catalog()
    require(
        set(levels)
        == set(score["rgb"])
        == set(spec["archives"])
        == set(spec["expected"]),
        "incomplete level catalog",
    )
    native = ROOT / "native.npz"
    require(sha(native) == lock["sha256"][str(native)], "native image drift")
    rows = []
    pictures = {}
    cpu_delta = {}
    per_level = {}
    cast = None
    with (
        np.load(native, allow_pickle=False) as reference,
        np.load(directory / "frames.npz", allow_pickle=False) as frames,
    ):
        require(
            set(frames.files) == set(levels) and len(frames.files) == 74,
            "incomplete or duplicate frame archive",
        )
        for name, row in levels.items():
            folder, info = audit.source(name, row)
            require(
                spec["archives"][name]
                == [row["run"], row["camera_sha256"], sha(folder / "family.json")],
                "source archive mismatch",
            )
            ids, poses = audit.poses(name, info)
            np.testing.assert_array_equal(poses, reference[name + "-poses"])
            level = Level(name)
            np.testing.assert_array_equal(ids, list(level.slots))
            original = reference[name]
            rgb = checked_frame(frames[name], score["rgb"][name])
            if score["rgb"][name] != spec["expected"][name]:
                if cast is None:
                    cast = audit.host_cast()
                cpu = checked_frame(
                    source_replay(level, poses, cast), spec["expected"][name]
                )
                cpu_delta[name] = np.any(cpu != rgb, axis=-1).sum((1, 2)).tolist()
            pictures[name] = (original, rgb)
            measurements = [
                (name, t, mark)
                for t, state in enumerate(poses)
                for mark in audit.observations(level, ids, state, original[t], rgb[t])
            ]
            rows.extend(measurements)
            per_level[name] = audit.summary([r for _, _, r in measurements])
    require(sorted(cpu_delta) == score["different_from_cpu"], "CPU comparison mismatch")
    points = [r for _, _, r in rows]
    overall = audit.summary(points)
    require(
        overall["expected"] == 2016 and overall["original_visible"] == 2012,
        "original landmarks changed",
    )
    report = {
        "evaluation_sha256": sha(directory / "evaluation.json"),
        "frames_sha256": score["frames_sha256"],
        "native_sha256": sha(native),
        "layers_sha256": sha(LOCK),
        "verifier_sha256": sha(__file__),
        "device": score["device"],
        "engine": score["engine"],
        "frames": score["frames"],
        "levels": per_level,
        "all": overall,
        "roles": {
            role: audit.summary([r for r in points if r["role"] == role])
            for role in ROLES.values()
        },
        "different_pixels_from_cpu_by_step": cpu_delta,
        "frames_identical_to_cpu": score["frames"]
        - sum(bool(n) for values in cpu_delta.values() for n in values),
        "exceptions": [
            {"level": name, "step": t, **r}
            for name, t, r in rows
            if r["error"] is None or r["error"] > 0.01
        ],
        "h9_goal": next(
            r for name, t, r in rows if name == H9 and t == 0 and r["role"] == "goal"
        ),
    }
    return report, rows, pictures


def compare(directory, out):
    score = receipt(directory)
    lock = read(LOCK)
    spec = plan_for(read(directory / "reservation.json")["plan"], score, lock)
    report, rows, pictures = measure(directory, score, spec, lock)
    report.update(
        run=directory.name,
        receipt_sha256=sha(directory / "receipt.json"),
        reservation_sha256=sha(directory / "reservation.json"),
    )
    out.mkdir(parents=True, exist_ok=False)
    audit.save_landmarks(out, rows)
    audit.examples(out, pictures, ray_label="Source layers · L4")
    Image.fromarray(
        np.concatenate(
            [np.hstack(pair) for pair in zip(*pictures[H9], strict=True)], axis=0
        )
    ).save(out / "h9.png")
    write(out / "comparison.json", report)
    print("Native role comparison", report["all"])
    print(
        "Frames identical to CPU",
        report["frames_identical_to_cpu"],
        "of",
        score["frames"],
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    compare(args.directory, args.out)
