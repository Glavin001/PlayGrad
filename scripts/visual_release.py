"""Audit a completed RGB run, copy compact evidence and build a deterministic ZIP."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image

from playgrad.files import read, sha, write
from playgrad.visual_loop import Actor

USAGE = """PlayGrad native RGB pilot
==========================

Requires Python 3.11+ with NumPy. No game installation is needed.
Load an Actor once. Call reset() when a new episode starts.
Use one HWC uint8 image per decision.

    from visual_loop import Actor
    h4 = Actor("actor.npz", "h4")
    action = h4(h4_rgb)
    gallery = Actor("actor.npz", "aim")
    x, y, click = gallery(gallery_rgb)

H4 uses 125 x 125 RGB from the Kinetix pixel renderer. Convert normalized
RGB to uint8 by rounding 255 times each value. Swap axes 0 and 1 and
reverse the output rows to get the upright image. Send all six controls
to original Kinetix in continuous mode. Only slot 4 is active here.

For the Player-1 base_2d_aim game, use the public GymEnv display capture,
box-filtered to width 224 and height 126. Use normalized absolute pointer
coordinates x and y from 0 to 1000. Click the left button if click is 1.
The action lasts 200 ms. The measured pilot used difficulty 3.

Only these two control schemas were trained. The policy was fitted by
imitation on generated H4 starts and native gallery demonstrations.
"""


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def paired(first, second):
    delta = np.subtract(first, second, dtype=float)
    rng = np.random.default_rng(750901)
    reps = rng.choice(delta, size=(10000, len(delta))).mean(axis=1)
    return {
        "paired": len(delta),
        "mean": float(delta.mean()),
        "paired_95": np.percentile(reps, [2.5, 97.5]).tolist(),
    }


def split_proof(source):
    """Check exact generated scene identity after the original float32 conversion."""
    h4 = lines(source / "h4-actor.jsonl")
    gallery = lines(source / "gallery.jsonl")
    fit = read(source / "fit.json")
    count = read(source / "search.json")["starts"]
    rng = np.random.default_rng(314159)
    train = np.c_[rng.uniform(0.65, 1.45, count), rng.uniform(-0.8, 0.8, count)]
    test = np.asarray([[r["gap"], r["vx"]] for r in h4])
    x = read("fixtures/h4-scene.json")["env_state"]["polygon"][4]["position"][0]

    def key(rows):
        pairs = rows.astype(np.float32)
        pairs[:, 0] = np.float32(x) - pairs[:, 0]
        return {tuple(row) for row in pairs}

    assert len(key(train)) == count
    assert len(key(test)) == len(test)
    assert not key(train) & key(test)
    labels = fit["gallery_labels"] // 4
    seeds = [r["seed"] for r in gallery if r["kind"] == "actor"]
    assert not set(seeds) & set(range(314000, 314000 + labels))
    return {
        "h4_train_seed": 314159,
        "h4_test_seed": 721531,
        "h4_training_scenes": len(train),
        "h4_test_including_named": len(test),
        "player_train_first": 314000,
        "player_train_count": labels,
        "player_test_first": min(seeds),
        "player_test_count": len(seeds),
    }


def audit(out):
    meta = read(out / "evaluation.json")
    assert read(out / "terminal.json")["status"] == "completed"
    for name, digest in meta["sha256"].items():
        if name.endswith((".rgb", "-labels.npz")):
            continue
        assert sha(out / name) == digest, name
    h4 = {}
    for key, result in meta["h4"].items():
        rows = lines(out / f"h4-{key}.jsonl")
        assert len(rows) == 1 + result["episodes"]
        assert rows[0]["named"] and rows[0]["event"] == result["named_event"]
        assert all(
            len(r["actions"]) == r["steps"] and (r["event"] or r["steps"] == 256)
            for r in rows
        )
        assert len({(r["gap"], r["vx"]) for r in rows}) == len(rows)
        h4[key] = rows[1:]
        assert sum(r["event"] == 1 for r in rows[1:]) == result["successes"]
        assert np.isclose(
            np.mean([r["return"] for r in rows[1:]]), result["mean_return"]
        )
    gallery = {}
    trials = lines(out / "gallery.jsonl")
    for key, result in meta["gallery"].items():
        rows = [r for r in trials if r["kind"] == key]
        assert len(rows) == len({r["seed"] for r in rows}) == result["episodes"]
        assert all(len(r["steps"]) == 4 for r in rows)
        gallery[key] = rows
        returns = [sum(s["reward"] for s in r["steps"]) for r in rows]
        assert np.isclose(np.mean(returns), result["mean_return"])
        assert sum(s["reward"] > 0 for r in rows for s in r["steps"]) == result["hits"]
    gallery_actor = Actor(out / "actor.npz", "aim")
    for i, s in enumerate(gallery["actor"][0]["steps"]):
        frame = np.asarray(Image.open(out / f"gallery-{i}.png"))
        assert hashlib.sha256(frame.tobytes()).hexdigest() == s["rgb"]
        assert gallery_actor(frame) == s["action"]
    deltas = {}
    for key in ("initial", "frozen_frame"):
        assert [(r["gap"], r["vx"]) for r in h4[key]] == [
            (r["gap"], r["vx"]) for r in h4["actor"]
        ]
        deltas[f"h4_win_rate_over_{key}"] = paired(
            *[[int(r["event"] == 1) for r in h4[k]] for k in ("actor", key)]
        )
    assert [r["seed"] for r in gallery["actor"]] == [
        r["seed"] for r in gallery["initial"]
    ]
    deltas["gallery_return_over_initial"] = paired(
        *[
            [sum(s["reward"] for s in r["steps"]) for r in gallery[k]]
            for k in ("actor", "initial")
        ]
    )
    return deltas


def prepare(source, dest):
    deltas = audit(source)
    for name, digest in read(source / "evaluation.json")["sha256"].items():
        assert sha(source / name) == digest
    assert sha(source / "visual_loop.py") == sha("playgrad/visual_loop.py")
    dest.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if (
            item.suffix in {".jsonl", ".json", ".png", ".npz", ".py"}
            and item.name != "h4-labels.npz"
        ):
            shutil.copyfile(item, dest / item.name)
    with ZipFile(dest / "actor.zip", "w") as archive:
        for name, blob in [
            ("USAGE.txt", USAGE.encode()),
            ("visual_loop.py", (dest / "visual_loop.py").read_bytes()),
            ("actor.npz", (dest / "actor.npz").read_bytes()),
        ]:
            archive.writestr(ZipInfo(name), blob, compress_type=ZIP_DEFLATED)
    sources = dict(
        row.split() for row in Path("locks/sources.txt").read_text().splitlines()
    )
    write(
        dest / "audit.json",
        {
            "splits": split_proof(source),
            "paired_differences": deltas,
            "upstream": {
                k: v for k, v in sources.items() if k.endswith(("Kinetix", "Player-1"))
            },
            "sources": {
                str(f): sha(f)
                for f in [
                    Path("playgrad/visual_loop.py"),
                    *sorted(Path("scripts").glob("visual_*.py")),
                ]
            },
            "zip_sha256": sha(dest / "actor.zip"),
        },
    )
    print(json.dumps(deltas, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    prepare(args.source, args.dest)
