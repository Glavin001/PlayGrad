"""Binary gate, strict pairing, provenance and post-selection outcomes."""

import numpy as np
import pytest

from playgrad.files import read
from scripts.h4_accept import OUT, UPDATES, choose, gaps
from scripts.h4_accept_score import score


def test_gate():
    a = [{"gap": 0.6, "score": 1.1, "event": 1}, {"gap": 1.5, "score": 0.1, "event": 0}]
    b = [
        {"gap": 0.6, "score": 0.2, "event": 0},
        {"gap": 1.5, "score": 1.39, "event": 1},
    ]
    result = choose(a, b)
    assert result["delta"] > 0 and result["choice"] == "base"
    assert result["lost"] == [0] and result["gained"] == [1]
    assert choose(a, a)["choice"] == "base"
    assert choose(a, [a[0], b[1]])["choice"] == "actual"
    with pytest.raises(ValueError):
        choose(a, list(reversed(b)))


def test_frozen_selection_and_post_selection_audit(tmp_path):
    assert len(set(np.concatenate([gaps(i) for i in UPDATES]))) == 256
    actual = score()
    assert actual == read(OUT / "evaluation.json")
    assert actual["summary"]["selected"]["trials"] == 512
    for row in actual["rows"]:
        assert row["selected"] == row[row["choice"]]
    other = tmp_path / "changed.json"
    other.write_text("{}")
    with pytest.raises(ValueError, match="frozen"):
        score(other)
