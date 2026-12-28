from collections import Counter
from pathlib import Path

import pytest

from playgrad.files import read
from scripts.verify_family_plans import cases, CHECKS, check_case


def test_all_local_cases_are_bounded_and_unique(tmp_path):
    models = read("reports/families.json")["levels"]
    pending = list(cases(models))
    for mode in CHECKS:
        batches = [levels for kind,levels in pending if kind == mode]
        assert all(1 <= len(b) <= (1 if mode=="family-train" else 4) for b in batches)
        assert Counter(k for b in batches for k in b) == Counter(models.keys())
    with pytest.raises(ValueError, match="Unrecognized"):
        check_case(tmp_path, "family-train", list(models)[:5], {})
    with pytest.raises(ValueError, match="Unrecognized"):
        check_case(tmp_path, "unknown", [next(iter(models))], {})
    assert not list(Path(tmp_path).iterdir())
