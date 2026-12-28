"""Offline checks of independent Kinetix closed-loop development evidence."""

import gzip
import json
from pathlib import Path

import numpy as np

from playgrad.files import read, sha
from playgrad.procedural.partition import digest, seed_for
from reference.entity_epoch import MODES, excluded

RUN = Path("reports/entity-epoch")


def unpack(name):
    return json.loads(gzip.decompress((RUN / name).read_bytes()))


def test_exact_native_resets_and_pairing():
    results = read(RUN / "original.json")
    train = read(RUN / "evaluation.json")
    assert results["training_sha256"] == sha(RUN / "evaluation.json")
    assert (
        results["frozen_sha256"]
        == train["frozen_sha256"]
        == sha(RUN / "ckpt/actor_000008.npz")
    )
    scenes = unpack("scenes.json.gz")
    assert results["train_excluded_hazard_seeds"] == [
        r["seed"] for r in scenes if r["split"] == "train" and excluded(r["scene"])
    ]
    dev = [r for r in scenes if r["split"] == "dev"]
    assert results["count"] == len(dev) == 12
    for i, (row, ref, cpu) in enumerate(
        zip(dev, results["episodes"], train["development"]["episodes"], strict=True)
    ):
        index = train["base_index"] + i % train["dev_per_size"]
        size = row["size"]
        assert row["seed"] == ref["seed"] == cpu["seed"] == seed_for(size, "dev", index)
        assert ref["dynamics"] == seed_for(size, "dev", index, "dynamics")
        assert ref["reset_sha256"] == digest(row["scene"])
        assert ref["excluded_hazard_pairs"] == excluded(row["scene"])
        for name in MODES:
            assert ref[name]["cpu"] == cpu[name]
            native = ref[name]["original"]
            assert (
                native["opening_feature_error"] <= 1e-5
                and native["opening_action_error"] <= 1e-5
            )
            assert ref[name]["same_event"] == (native["event"] == cpu[name]["event"])


def test_native_commands_and_hard_events():
    report = read(RUN / "original.json")
    assert report["frames_sha256"] == sha(RUN / "original-frames.json.gz")
    traces = unpack("original-frames.json.gz")
    assert len(traces) == 36
    for i, trace in enumerate(traces):
        row = report["episodes"][i // 3]
        mode = MODES[i % 3]
        result = row[mode]["original"]
        assert trace["seed"] == row["seed"] and trace["mode"] == mode
        frames = trace["frames"]
        assert 0 < len(frames) == result["steps"] <= 64
        assert sum(f["reward"] for f in frames) == result["score"]
        assert not any(f["done"] for f in frames[:-1])
        assert bool(frames[-1]["done"]) != result["window_end"]
        assert frames[-1]["event"] == result["event"]
        assert frames[-1]["excluded_hazard"] == result["excluded_hazard"]
        assert digest([f["action"] for f in frames]) == result["commands_sha256"]
        for j, f in enumerate(frames, 1):
            a = np.array(f["action"])
            assert f["step"] == j and np.all(np.abs(a) <= 1) and np.all(a[4:] >= 0)
            assert np.all(a[~np.isin(np.arange(6), row["active"])] == 0)
            assert f["goal"] == (f["event"] == 1)
            assert f["done"] == (f["event"] != 0)
            if f["excluded_hazard"]:
                assert f["event"] == -1 and row["excluded_hazard_pairs"]
