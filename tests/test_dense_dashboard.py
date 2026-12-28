"""Check the snapshot and local interaction without scheduling or loading a trainer."""

import json
import subprocess
import sys
from pathlib import Path


def test_pending_runs_and_curve_integrity(tmp_path):
    import pytest
    from playgrad.files import write
    from scripts.dense_dashboard import build

    pending = dict(
        method="shac", task="wheel", seed=90, status="awaiting scores", error="private path"
    )
    family = tmp_path / "dense/family-summary.json"
    write(family, {"rows": [pending]})
    row = build(tmp_path)["wheel"]["runs"][0]
    assert row["status"] == "awaiting scores"
    assert "wins" not in row and "error" not in row
    points = [
        dict(update=i, decisions=i * 128, wins=i % 32, log_s=i * 0.5, score=i * 0.01)
        for i in range(65)
    ]
    scored = dict(pending, status="scored", points=points)
    write(family, {"rows": [scored]})
    assert build(tmp_path)["wheel"]["runs"][0]["returns"][-1] == 0.64
    scored["points"].pop(2)
    write(family, {"rows": [scored]})
    with pytest.raises(ValueError, match="Nonconsecutive"):
        build(tmp_path)
    write(family, {"rows": []})
    write(
        tmp_path / "dense/summary.json",
        {
            "rows": [
                dict(
                    pending,
                    status="scored",
                    wins=[],
                    elapsed_log_s=[],
                    curve="dense/family-summary.json",
                    curve_sha256="wrong",
                )
            ]
        },
    )
    with pytest.raises(ValueError, match="digest"):
        build(tmp_path)


def test_dashboard(tmp_path):
    from scripts.dense_dashboard import build, render
    from playgrad.viewer import PUBLICATIONS

    payload = build()
    assert PUBLICATIONS["/dense.html"] == Path("reports/dense.html")
    assert "/dense/summary.json" not in PUBLICATIONS
    h4 = next(r for r in payload["h4"]["runs"] if r["method"] == "nablapo" and r["seed"] == 92)
    assert h4["wins"].index(max(h4["wins"])) == 130
    assert h4["wins"][-1] == 17
    assert payload["original"]["runs"][0]["wins"][-1] == 12
    assert payload["reinforce"]["runs"][0]["decisions"][-1] == 65520
    content = render(payload)
    assert "ckpt/" not in content and "receipt.json" not in content
    # Exercise empty results even after the real family suite has finished.
    payload["wheel"]["runs"] = [dict(method="ppo", seed=90, status="awaiting scores")]
    path = tmp_path / "snapshot.html"
    path.write_text(render(payload))
    subprocess.run([".venv-player/bin/python", __file__, str(path)], check=True, timeout=45)


def browser(path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        b = p.chromium.launch(args=["--disable-gpu"])
        page = b.new_page(viewport={"width": 1280, "height": 900}, offline=True, has_touch=True)
        page.set_default_timeout(3000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on(
            "request",
            lambda req: errors.append(req.url) if not req.url.startswith("file:") else None,
        )
        page.goto(path.resolve().as_uri())
        data = json.loads(page.locator("#series").text_content())
        page.select_option("#seed", "92")
        page.select_option("#focus", "nablapo-92")
        page.click("#peak")
        assert page.input_value("#slider") == "130"
        assert page.inner_text("#wins") == "32"
        page.locator("#slider").press("ArrowRight")
        assert page.input_value("#slider") == "131"
        page.click("#final")
        assert page.inner_text("#wins") == "17"
        page.click('[data-axis="updates"]')
        page.locator("#plot").tap()
        assert 120 <= int(page.input_value("#slider")) <= 136
        page.select_option("#metric", "returns")
        page.click("#final")
        selected = next(
            r for r in data["h4"]["runs"] if r["seed"] == 92 and r["method"] == "nablapo"
        )
        assert abs(float(page.inner_text("#wins")) - selected["returns"][-1]) < 0.00051
        page.click('[data-axis="time"]')
        page.select_option("#seed", "all")
        page.click('[data-method="nablapo"]')
        assert not page.locator('[data-run^="nablapo-"]').count()
        page.set_viewport_size({"width": 375, "height": 840})
        for task in ("wheel", "arm", "h4", "original", "reinforce"):
            page.locator(f'[data-task="{task}"]').tap()
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            if task == "wheel":
                assert page.is_visible("#empty") and page.is_disabled("#slider")
                assert "awaiting scores" in page.inner_text("#rows")
            elif task == "original":
                page.click("#peak")
                assert page.input_value("#slider") == "5"
                assert page.inner_text("#wins") == "14"
            elif task == "reinforce":
                assert "65,520" in page.inner_text("#position")
        b.close()
        assert not errors, errors


if __name__ == "__main__":
    browser(Path(sys.argv[1]))
