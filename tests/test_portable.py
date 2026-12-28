from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from playgrad.files import read, sha, write
from scripts.transfer_infer import predictor
from scripts.transfer_panel import ROOT, LARGE, check_lock

EXPORT = Path("reports/official/portable")


def test_portable_provenance_replay_and_latency():
    totals = 0
    for root in (ROOT,LARGE):
        summary = read(root/"summary.json")
        for job,source in check_lock(root)["runs"].items():
            out = EXPORT/job
            timing = read(out/"timing.json")
            spec = read(out/"policy_spec.json")
            provenance = spec.pop("provenance")
            bench = Path("reports/modal")/job/"bench"
            original = read(bench/"policy_spec.json")
            assert original.pop("provenance")["library_version"] == provenance["library_version"]
            assert spec == original and provenance["source_spec_sha256"] == source["policy"]
            assert provenance["checkpoint_sha256"] == source["checkpoints"]["final"]["sha256"]
            assert provenance["actor"] == "ema" and provenance["job"] == job
            assert provenance["update"] == source["checkpoints"]["final"]["update"]
            assert timing["policy_sha256"] == sha(out/"policy_spec.json")
            assert timing["panel_sha256"] == sha(root/"summary.json")
            assert timing["exact"] and 0 < timing["median_us"] <= timing["p95_us"]
            cases = summary["runs"][job]["cases"]
            assert timing["decisions"] == sum(v["final"]["steps"] for v in cases.values())
            assert timing["cases"] == len(cases)
            totals += timing["decisions"]
            with np.load(out/"example.npz") as example:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", "overflow encountered in exp")
                    action = predictor(out)(example["observation"])
                np.testing.assert_allclose(action, example["command"], atol=1e-6,rtol=0)
                assert np.isfinite(action).all()
    assert totals == 14814


def test_isolated_replay_rejects_bad_input_and_weights(tmp_path):
    release = EXPORT/"transfer-h4-disk-001"
    subprocess.run([sys.executable,"scripts/transfer_infer.py",str(release)],check=True)
    with pytest.raises(ValueError,match="finite"):
        predictor(release)(np.array([np.inf]))
    write(tmp_path/"policy_spec.json",read(release/"policy_spec.json"))
    (tmp_path/"actor.npz").write_bytes(b"bad")
    with pytest.raises(ValueError,match="Corrupt"):
        predictor(tmp_path)
