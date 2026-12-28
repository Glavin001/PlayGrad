from pathlib import Path

import numpy as np
import pytest

from playgrad.files import read
from scripts.refine_intervals import LEVELS, aggregate, estimate, panel


def test_fixed_anchor_weights_and_paired_intervals():
    both = np.zeros(500, bool)
    both[:20] = True
    matched = estimate("l/gears",both,both)
    assert matched["weighted_original"] == .2
    assert matched["paired_95"] == [0.,0.]
    assert matched["status"] == "within_sample"
    changed = both.copy()
    changed[20:140] = True
    result = estimate("l/gears",both,changed)
    assert result["delta"] == pytest.approx(.2)
    assert result["paired_95"] == pytest.approx([.2,.2])
    assert result["status"] == "outside_gate"
    assert estimate("l/gears",~np.ones(500,bool),~np.ones(500,bool))["status"]=="no_shared_success"


def test_paired_reproduction():
    from scripts.kinetix_matrix_policy import schedules, signature
    root = Path("reports/refined")
    report = aggregate(root)
    assert report == read(root/"summary.json")
    assert len(report["sources"]) == 2*len(LEVELS)
    assert all(panel(name).shape == (500,256,6) for name in LEVELS)
    baseline=read("reports/kinetix_matrix_long.json")
    for name, row in baseline["levels"].items():
        assert signature(schedules(name)) == row["actions_sha256"]
