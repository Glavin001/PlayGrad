"""The public native actor must reproduce saved decisions without simulator imports."""

import ast
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from playgrad.files import read, sha
from playgrad.visual_loop import LAG, SHAPE, SHAPES, Actor, History
from scripts.visual_client import actor
from scripts.visual_release import audit, lines, split_proof

ROOT = Path("reports/visual-native")


def frame(name):
    return np.asarray(Image.open(ROOT / name))


def test_native_feedback_and_history():
    a = Actor(ROOT / "actor.npz", "h4")
    start, later = frame("h4-0.png"), frame("h4-5.png")
    history = History("h4")
    for _ in range(LAG):
        first = history.encode(start[None])
    motion = history.encode(later[None])
    assert first[0, -1] == 0 and motion[0, -1] == 1
    assert not np.array_equal(first, motion)
    decision = a(start)
    assert np.isclose(
        decision[4], lines(ROOT / "h4-actor.jsonl")[0]["actions"][0], atol=1e-6
    )
    assert all(v == 0 for i, v in enumerate(decision) if i != 4)
    for _ in range(LAG - 1):
        a(start)
    with_motion = a(later)
    a.reset()
    assert a(start) == decision
    for _ in range(LAG - 1):
        a(start)
    assert not np.allclose(with_motion, a(start))
    with pytest.raises(ValueError):
        a(start.astype(float))
    with pytest.raises(ValueError):
        a(start[:20])
    with pytest.raises(ValueError):
        a.batch(np.stack([start, start]))


def test_standalone_package(tmp_path):
    with ZipFile(ROOT / "actor.zip") as z:
        assert sorted(z.namelist()) == ["USAGE.txt", "actor.npz", "visual_loop.py"]
        z.extractall(tmp_path)
    assert sha(tmp_path / "visual_loop.py") == sha("playgrad/visual_loop.py")
    assert sha(tmp_path / "actor.npz") == sha(ROOT / "actor.npz")
    tree = ast.parse((tmp_path / "visual_loop.py").read_text())
    assert not any(isinstance(node, ast.ImportFrom) for node in ast.walk(tree))
    imports = {
        mod.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for mod in node.names
    }
    assert imports == {"sys", "json", "numpy"}
    for schema, name in (("aim", "gallery-0.png"), ("h4", "h4-0.png")):
        expected = Actor(tmp_path / "actor.npz", schema)
        rgb = frame(name)
        assert rgb.shape == SHAPE[schema]
        with actor(tmp_path, schema, 1) as (rpc, _):
            for _ in range(LAG + 2):
                assert np.allclose(rpc(rgb.tobytes())[0], expected(rgb))
            rpc()
            expected.reset()
            assert np.allclose(rpc(rgb.tobytes())[0], expected(rgb))


def test_invalid_parameters(tmp_path):
    p = {k: np.zeros(shape, np.float32) for k, shape in SHAPES.items()}
    p["head"][1, 0] = np.nan
    np.savez(tmp_path / "invalid.npz", **p)
    with pytest.raises(ValueError):
        Actor(tmp_path / "invalid.npz", "aim")


def test_original_panel_evidence():
    summary = read(ROOT / "evaluation.json")
    evidence = read(ROOT / "audit.json")
    assert sha(ROOT / "actor.zip") == evidence["zip_sha256"]
    assert audit(ROOT) == evidence["paired_differences"]
    assert split_proof(ROOT) == evidence["splits"]
    assert read(ROOT / "terminal.json")["elapsed_seconds"] < 600
    assert (
        summary["h4"]["actor"]["episodes"]
        == summary["gallery"]["actor"]["episodes"]
        == 100
    )
    assert (
        summary["h4"]["actor"]["successes"] > summary["h4"]["frozen_frame"]["successes"]
    )
    assert summary["gallery"]["actor"]["hits"] > summary["gallery"]["initial"]["hits"]
    assert read(ROOT / "search.json")["starts"] == 101
    assert read(ROOT / "fit.json")["gallery_labels"] == 96
