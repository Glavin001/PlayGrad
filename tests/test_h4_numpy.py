"""Check the isolated controller against the actual locked training checkpoints."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from playgrad.files import read, sha
from playgrad.inference import load
from scripts import h4_latency as bench


@pytest.fixture
def example():
    spec = importlib.util.spec_from_file_location("h4_numpy", bench.ROOT / "h4_numpy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_standalone_controls(tmp_path):
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    names = bench.deploy(isolated)
    lock = read("reports/dense/selection/selected.json")["selections"]
    assert len(lock) == len(names) == 9
    q = np.array(read("fixtures/h4-reset.json")["q"])
    np.testing.assert_array_equal(bench.OBS[0][:2], q[:2] - q[6:8])
    for n, selected in zip(names, lock, strict=True):
        assert n == f"{selected['method']}-{selected['seed']}"
        inv = bench.inventory(n)
        assert inv["network"] == 4 * 32 + 32 + 32 * 32 + 32 + 32 + 1 == 1249
        assert inv["normalizer"] == 8 and inv["parameter_bytes"] == 5028
        timing, results = bench.invoke(isolated, n, warmup=1, calls=5)
        assert sum(timing[k] for k in ("startup", "imports", "load", "first")) == timing["cold_total"]
        assert results["action"] == results["predictions"][0]
        path = Path(selected["checkpoint"])
        assert sha(path) == selected["checkpoint_sha256"]
        # Use the locked full snapshot rather than the exported actor for the oracle.
        oracle = tmp_path / "oracle" / n
        (oracle / "ckpt").mkdir(parents=True)
        (oracle / "policy_spec.json").write_bytes((path.parent.parent / "policy_spec.json").read_bytes())
        (oracle / "ckpt" / f"actor_{selected['update']:06d}.npz").write_bytes(path.read_bytes())
        actor = load(oracle, selected["update"])
        expected = [[0, 0, 0, 0, float((actor(x)[0] + 1.0) * 0.5), 0] for x in bench.OBS]
        np.testing.assert_array_equal(results["predictions"], expected)


def test_only_required_files_and_input_checks(example, tmp_path):
    control = example.load("shac-94")
    for bad in ([0.0], [[1, 2, 3, 4]], [1, 2, np.inf, 4], [np.nan, 0, 0, 0]):
        with pytest.raises(ValueError, match="four finite"):
            control(bad)
    with pytest.raises(ValueError, match="Choose"):
        example.load("../oops")
    example.ROOT = tmp_path
    (tmp_path / "actors.json").write_text("[]")
    with pytest.raises(ValueError, match="Changed export"):
        example.load("shac-94")


def test_single_call_latency_distribution():
    stats = bench.distribution([1000, 3500, 8000])
    assert stats["n"] == 3
    assert stats["p0"] == 1 and stats["p50"] == 3.5 and stats["p100"] == 8
    assert stats["p50"] < stats["p95"] < stats["p99"] < stats["p100"]
