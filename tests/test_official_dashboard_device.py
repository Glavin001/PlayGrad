"""Public device qualification controls, partial summaries and offline frame provenance."""

import shutil
import subprocess
import sys
from pathlib import Path

H4 = "s/h4_thrust_aim"
OTHER = "l/mjc_half_cheetah"


def test_qualification_projection_and_controls(tmp_path):
    from playgrad.files import sha, write
    from scripts.official_dashboard import build, device, render

    folder = tmp_path / "device"
    summary = folder / "summary.json"
    empty = tmp_path / "absent.html"
    page = tmp_path / "fixture.html"
    assert device(tmp_path) is None
    empty.write_text(render(build(tmp_path)))
    source = Path("reports/modal/families-tape-001/levels") / H4 / "mixed.png"
    dest = tmp_path / "modal/private-run/levels" / H4 / "mixed.png"
    dest.parent.mkdir(parents=True)
    shutil.copyfile(source, dest)
    motion = {
        "mujoco": {"worst_p95": 0.01, "event_match": True},
        "jax2d": {"worst_p95": 0.02, "event_match": True},
    }
    score = {
        "decisions": 120,
        "wins": 1,
        "hazards": 2,
        "reward_max_abs": 1e-8,
        "entity_error": 0,
        "private": "hidden field",
    }
    good = {
        "run": "private-run",
        "controls": {"4": "consistent"},
        "sensitivity_check": True,
        "motion": motion,
        "warnings": {},
        "frames": 9,
        "camera_sha256": sha(dest),
        "changed": True,
        "scoring": score,
    }
    issue = {
        **good,
        "controls": {"1": "unstable FD"},
        "sensitivity_check": False,
        "scoring": None,
        "motion": {**motion, "mujoco": {"worst_p95": 0.04, "event_match": False}},
    }
    data = {
        "levels": {H4: good, OTHER: issue, "../../hidden": good},
        "totals": {"executed": 2, "sensitivity": 1},
    }
    write(summary, data)
    snapshot = build(tmp_path)
    rows = {r["name"]: r for r in snapshot["device"]["rows"]}
    assert len(rows) == 74 and rows[H4]["strip"] and not rows[OTHER]["strip"]
    html = render(snapshot)
    assert (
        "private-run" not in html
        and "hidden field" not in html
        and "../../hidden" not in html
    )
    page.write_text(html)
    dest.write_bytes(b"changed")
    assert not next(r for r in device(tmp_path)["rows"] if r["name"] == H4)["strip"]
    data["totals"]["executed"] = 74
    write(summary, data)
    assert device(tmp_path) is None
    summary.write_text('{"levels":')
    assert device(tmp_path) is None
    subprocess.run(
        [".venv-player/bin/python", __file__, str(empty), str(page)],
        check=True,
        timeout=30,
    )


def browser(empty, fixture):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        engine = p.chromium.launch(
            args=["--disable-gpu", "--disable-background-networking"]
        )
        errors = []
        for width in (1280, 360):
            page = engine.new_page(
                viewport={"width": width, "height": 840}, offline=True
            )
            page.set_default_timeout(3000)
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.goto(empty.as_uri())
            assert not page.is_visible("#device") and not page.is_visible("#deviceLink")
            page.goto(fixture.as_uri())
            page.click("#deviceLink")
            assert "2 of 74" in page.inner_text("#deviceTotals")
            assert "1.1.0" in page.inner_text("#device") and "1.0.5" in page.inner_text(
                "#device"
            )
            assert "120 decisions" in page.inner_text("#deviceFacts")
            assert (
                page.locator("#deviceStrip").evaluate("img=>img.naturalWidth") == 1125
            )
            page.select_option("#deviceFilter", "fd")
            assert page.input_value("#deviceLevel") == OTHER
            assert "unstable FD" in page.inner_text("#deviceFacts")
            assert "Pending" in page.inner_text("#deviceFacts") and not page.is_visible(
                "#deviceStrip"
            )
            page.click("#deviceCount")
            assert page.locator("#deviceRows tr").count() == 1
            page.select_option("#deviceFilter", "event")
            assert "*" in page.inner_text("#deviceRows")
            page.select_option("#deviceFilter", "pending")
            assert page.locator("#deviceRows tr").count() == 73
            page.select_option("#deviceFilter", "all")
            page.locator("#deviceRows").get_by_role(
                "button", name=H4, exact=True
            ).click()
            assert page.input_value("#deviceLevel") == H4
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            page.close()
        engine.close()
        assert not errors, errors


if __name__ == "__main__":
    browser(*map(Path, sys.argv[1:]))
