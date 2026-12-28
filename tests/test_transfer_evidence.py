"""Guard the separation between a paired checkpoint, a final policy and a PPO timing test."""
from pathlib import Path

from playgrad.files import read
from scripts.transfer_summary import build


def test_family_comparison_rebuilds_with_verified_checkpoint_sources():
    comparison = build()
    assert comparison.count("0/20 → 0/20") == 3
    assert "9.25 hours · $9.78" in comparison
    assert "hopper-stand" in comparison
    for line in comparison.splitlines():
        if "transfer-gap.json" in line:
            assert line.count("|") == 10
    for name, counts, complete in [
        ("cartpole", (1, 0, 0, 20), True),
        ("halfcheetah", (17, 0, 0, 0), False),
        ("hopper", (0, 0, 0, 21), True),
        ("walker", (10, 5, 1, 1), False),
    ]:
        path = Path("reports/official/results") / f"transfer-{name}-001"
        record = read(path / "transfer-gap.json")
        assert record["curve"][0]["update"] == 0
        trained = record["curve"][1:]
        outcomes = [(r["engine"] == "goal", r["original"] == "goal") for r in trained]
        categories = [(True, True), (True, False), (False, True), (False, False)]
        assert tuple(outcomes.count(c) for c in categories) == counts
        assert tuple(record["paired"][k] for k in ("both", "lost", "gained", "neither")) == counts
        assert (record["final"] is not None) == complete
        row = next(line for line in comparison.splitlines() if path.name + "/" in line)
        assert ("Unfinished · last" in row) != complete
        assert ("Final 24414" in row) == complete
