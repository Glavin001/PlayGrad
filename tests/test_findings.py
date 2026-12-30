"""The research record holds together: its links lead somewhere, its quotes are in the journal, and runs.csv says what the scorer's rule says. CPU, seconds."""
import csv
import re
from pathlib import Path

from playgrad.stability.arms import ARMS
from reference.score_saves import COLUMNS, verdict

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
PAGES = [ROOT / "README.md", ROOT / "CLAUDE.md", ROOT / "GOAL.md", ROOT / "CRITIC_PLAN.md", *DOCS.glob("*.md"), *(DOCS / "research").glob("*.md")]


def test_links():
    broken = [(p.name, link) for p in PAGES for link in re.findall(r"\]\((?!http|#)([^)#\s]+)", p.read_text()) if not (p.parent / link).exists()]
    assert not broken, broken


def test_findings_quote_the_journal():
    findings, journal = (DOCS / "findings.md").read_text(), (DOCS / "stability-journal.md").read_text().lower()
    table = findings.split("## What was tried")[1].split("**Levels to leave out")[0]
    quotes = [q for part in re.findall(r"\bJ: ([^\n]*)", findings) for q in re.findall(r'"([^"]+)"', part)]
    quotes += [q for row in table.splitlines() if row.startswith("|") for q in re.findall(r'"([^"]+)"', row.rsplit("|", 2)[1])]
    assert len(quotes) > 20
    assert not [q for q in quotes if q.lower().rstrip(".") not in journal]


def test_rule():
    wins = lambda x: [[20 * i, int(c), 1] for i, c in enumerate(x, 1)]  # noqa: E731
    assert verdict(wins("0" * 5 + "1" * 10), 4096) == (True, .49, 10, 10)
    assert verdict(wins("1" * 10 + "0"), 4096)[0] is False  # won ten in a row and lost it
    assert verdict(wins("01" * 20), 4096) == (False, None, 20, 5)


def test_runs():
    with open(DOCS / "runs.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == COLUMNS and len(rows) > 100
    for r in rows:
        assert r["setup"] in ARMS or r["setup"].startswith("ppo-"), r
        for p in ("training", "original"):
            assert r[f"{p}_learned"] in ("yes", "no") and (r[f"{p}_learned"] == "yes") <= (r[f"{p}_last_ten_won"] == "10" and r[f"{p}_ten_in_a_row_from_M"] != ""), r
    assert len({(r["level"], r["setup"], r["seed"], r["decisions_M"]) for r in rows}) == len(rows)
