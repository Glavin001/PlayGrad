"""Audit the separate exploratory run without querying the original target panel."""

import gzip
import json

import numpy as np
import pytest

from playgrad import mistline_ppo as learner
from playgrad.files import read, sha
from playgrad.visual_loop import Actor
from scripts import mistline_adapt as experiment
from scripts.mistline_curves import verify_archive

OUT = experiment.DEST


def test_reject_changed_archived_ppo(tmp_path):
    changed = tmp_path / "ppo.py"
    changed.write_bytes((OUT / "ppo-original.py.txt").read_bytes() + b"# changed")
    with pytest.raises(ValueError, match="archive mismatch"):
        verify_archive(changed)


def test_archives_seeds_and_parameters():
    plan = verify_archive()
    report = read(OUT / "results.json")
    assert report["lock_sha256"] == sha(experiment.PLAN)
    assert report["transcript_sha256"] == sha(OUT / "episodes.json.gz")
    assert len(plan["fresh_training"]) == 125 and len(plan["fresh_evaluation"]) == 32
    assert learner.BATCH * learner.TURNS == experiment.BATCH
    assert learner.UPDATES * experiment.BATCH == 1000
    for arm, source in experiment.SOURCE.items():
        folder = OUT / arm
        assert sha(folder / "0.npz") == sha(experiment.v1.PARENT / f"{source}.npz")
        assert sha(folder / "visual_loop.py") == sha(
            experiment.v1.PARENT / "visual_loop.py"
        )
        for n in range(0, 1001, 200):
            path = folder / f"{n}.npz"
            assert sha(path) == report["weights"][arm][str(n)]
            actor = Actor(path, "aim")
            image = np.zeros((1, 126, 224, 3), np.uint8)
            action = actor.batch(image)
            encoded = actor.history.encode(image)
            output = np.asarray(learner.predict(actor.params, encoded))[0]
            expected = np.r_[
                np.rint(np.clip((output[:2] + 1) * 500, 0, 1000)), output[2] > 0
            ]
            np.testing.assert_array_equal(action[0], expected)


def test_curves_timing_and_transcripts():
    data = json.loads(gzip.decompress((OUT / "episodes.json.gz").read_bytes()))
    report = read(OUT / "results.json")
    plan = verify_archive()
    assert report["summary"] == experiment.summarize(data)
    assert experiment.area([0.4] * 4) == pytest.approx(0.4)
    starts = {}
    for phase in ("training", "evaluation"):
        for arm in experiment.SOURCE:
            episodes = data[phase][arm]
            if phase == "training":
                updates = report["training"][arm]
                assert [r["decisions"] for r in updates] == [200, 400, 600, 800, 1000]
                assert 0 < updates[-1]["elapsed"] <= 540
                for i, r in enumerate(updates):
                    assert r["reward"] == sum(
                        e["score"] for e in episodes[i * 25 : i * 25 + 25]
                    )
                panels = [episodes]
            else:
                assert set(episodes) == set(map(str, experiment.POINTS))
                panels = episodes.values()
            for panel in panels:
                assert [e["seed"] for e in panel] == plan["fresh_" + phase]
                for ep in panel:
                    assert len(ep["turns"]) == 8
                    first = ep["turns"][0]["rgb"]
                    assert starts.setdefault(first, ep["seed"]) == ep["seed"]
                    score = 0
                    for i, row in enumerate(ep["turns"]):
                        x, y, c = row["action"]
                        assert all(type(v) is int and 0 <= v <= 1000 for v in (x, y, c))
                        assert c in (0, 1) and 0 <= row["reward"] <= c
                        assert row["done"] == (i == 7)
                        if phase == "evaluation":
                            assert row["sent"] == row["rgb"]
                        score += row["reward"]
                        assert row["score"] == score
                        assert row["success"] == (i == 7 and score >= 5)
                    assert ep["success"] == (score >= 5) and ep["score"] == score
    assert len(starts) == 157
