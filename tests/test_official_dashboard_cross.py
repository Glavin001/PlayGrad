"""Verify distinct transfer specialists and level counts, including a local large fixture."""

import subprocess
import sys
from pathlib import Path

LARGE = "transfer-large-001"


def test_specialists_and_deterministic_levels(tmp_path):
    import pytest

    from playgrad.files import read, sha, write
    from scripts.official_dashboard import build, cross_level, render, solved_levels

    # Read current archived controls without rebuilding recorded playback.
    rows = cross_level(Path("reports/official"))
    expected = {
        "transfer-h4-001": (1, 0, 1, 90, 37),
        "transfer-h4-matched-001": (4, 1, 3, 107, 57),
        "transfer-h4-disk-001": (5, 2, 2, 126, 61),
        "transfer-wheel-001": (3, 1, 2, 83, 19),
        "transfer-arm-001": (2, 0, 2, 54, 18),
    }
    by_job = {r["id"]: r for r in rows}
    assert set(by_job) == set(expected) | {LARGE}
    row = by_job[LARGE]
    assert (row["initial"],row["final"],row["count"],row["unshared"]) == (1,2,39,27)
    assert row["random"] == {"initial":4,"final":34,"source":21,"noop":1}
    for job, counts in expected.items():
        row = by_job[job]
        small = row["name"][0] == "s"
        assert row["initial"] == 0
        assert row["count"] == (9 if small else 23)
        assert row["unshared"] == (5 if small else 12)
        assert row["random"]["initial"] == (20 if small else 11)
        assert (
            row["final"],
            row["source"],
            len(row["disjoint"]),
            row["random"]["final"],
            row["random"]["source"],
        ) == counts
    with pytest.raises(ValueError, match="deterministic"):
        solved_levels({"wins_by_level": [1] + [0] * 511, "wins": 1})

    # A synthetic L fixture exercises missing stages, independent digests and
    # controls, even if the large job has not completed. No publication writes.
    page = tmp_path / "cross.html"
    payload = build(tmp_path)
    assert payload["cross"] == []
    root = tmp_path / "official/cross-level/large"
    source = "l/h16_thruster_goal"
    names = [
        name
        for name in read("locks/inventory.json")["kinetix"]
        if name.startswith("l/")
    ]
    assert len(names) == 40 and source in names
    stages = {
        "initial": {"update": 0, "sha256": "actor-0"},
        "final": {"update": 24414, "sha256": "actor-1"},
    }
    write(
        root / "protocol.json",
        {"runs": {LARGE: {"level": source, "gpu": "L40S", "checkpoints": stages}}},
    )
    digest = sha(root / "protocol.json")
    cases = {
        name: {
            "training": name == source,
            "initial": {"event": "timeout"},
            "final": {"event": "goal" if name == source else "hazard"},
            "shared": [],
        }
        for name in names
    }
    summary = {
        "runs": {
            LARGE: {
                "cases": cases,
                "outside_wins": [],
                "disjoint_wins": [],
                "outside_levels": 39,
                "active": [4, 5],
            }
        },
        "protocol_sha256": digest,
    }
    write(root / "summary.json", summary)
    partial = cross_level(tmp_path / "official")[0]
    assert (
        partial["source"] is None and partial["random"] == {} and partial["final"] == 0
    )
    restricted = {
        name: {"restricted": {LARGE: {"won": name == source}}} for name in names
    }
    command = root / "commands/results.json"
    write(command, {"cases": restricted, "summary": sha(root / "summary.json")})
    panel = root / "procedural/l"
    write(
        panel / "panel.json",
        {
            "sample": "panel",
            "protocol": digest,
            "size": "l",
            "sampler": {"attempts_per_level": 5, "level_count": 512},
            "results": [LARGE + "/" + k for k in stages],
        },
    )

    def metric(n):
        return {"wins": 5 * n, "wins_by_level": [5] * n + [0] * (512 - n)}

    for k, stage in stages.items():
        write(
            panel / LARGE / (k + ".json"),
            {
                "panel": "panel",
                "actor": stage["sha256"],
                "metrics": metric(6 if k == "final" else 2),
                "update": stage["update"],
            },
        )
    controls = {
        "sample": "panel",
        "size": "l",
        "scores": {
            "noop": {"channels": [], "metrics": metric(1)},
            LARGE + "/source": {
                "channels": [4, 5],
                "actor": "actor-1",
                "job": LARGE,
                "metrics": metric(3),
            },
        },
    }
    write(root / "controls/l.json", controls)
    large = build(tmp_path)["cross"][0]
    assert large["count"] == 39 and large["source"] == 0
    assert large["random"] == {"initial": 2, "final": 6, "source": 3, "noop": 1}
    controls["sample"] = "wrong"
    write(root / "controls/l.json", controls)
    with pytest.raises(ValueError, match="control mismatch"):
        cross_level(tmp_path / "official")
    write(command, {"cases": restricted, "summary": "stale"})
    with pytest.raises(ValueError, match="panel mismatch"):
        cross_level(tmp_path / "official")
    payload["cross"] = [by_job[job] for job in expected] + [large]
    page.write_text(render(payload))
    subprocess.run(
        [".venv-player/bin/python", __file__, str(page)], check=True, timeout=25
    )


def browser(path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        engine = p.chromium.launch(
            args=["--disable-gpu", "--disable-background-networking"]
        )
        errors = []
        for width in (1280, 360):
            page = engine.new_page(
                viewport={"width": width, "height": 900}, offline=True
            )
            page.set_default_timeout(3000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(path.as_uri())
            body = page.locator("#cross")
            assert body.is_visible() and "no single generalist" in body.inner_text()
            rows = body.locator("tbody tr")
            assert rows.count() == 6
            assert rows.nth(2).locator("td").all_inner_texts() == [
                "0 → 5 / 9",
                "2 / 9",
                "2 / 5",
                "20 → 126 / 512",
                "61 / 512",
            ]
            assert (
                LARGE in rows.last.inner_text()
                and "2 → 6 / 512" in rows.last.inner_text()
            )
            assert "12 of 512 small" in body.inner_text()
            body.locator("summary").click()
            assert "s/h6_unicycle_right" in body.locator("#crossWins").inner_text()
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            assert body.evaluate(
                "node=>[...node.querySelectorAll('td,th')].every(e=>e.scrollWidth<=e.clientWidth+1)"
            )
            body.screenshot(path=path.with_name(f"cross-{width}.png"))
            page.close()
        engine.close()
        assert not errors, errors


if __name__ == "__main__":
    browser(Path(sys.argv[1]))
