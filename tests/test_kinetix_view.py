"""Run directly under .venv-player to refresh the three offline viewport captures."""

import subprocess
import sys
from pathlib import Path


def test_inspector_data():
    from scripts.kinetix_view import H4, build

    data = build()
    assert len(data["levels"]) == 74
    assert sum("probe" in level for level in data["levels"].values()) == 74
    for level in data["levels"].values():
        assert [r["horizon"] for r in level["gradients"]] == [1, 4, 8, 16]
        assert level["gradients"][0]["nonzero"] == 0
        assert (
            sum(
                a == b == "1"
                for a, b in zip(level["original"], level["port"], strict=True)
            )
            == level["long"]["shared_successes"]
        )
    assert data["levels"]["l/mjc_swimmer"]["warning_count"] == 1
    paper = data["agents"]["sfl-paper"]
    assert paper["wins_by_id"]["s/h2_one_wheel_car"]["original"] == 20
    assert paper["scores"]["all"]["port_wins"] == sum(
        wins["port"] for wins in paper["wins_by_id"].values()
    )
    h4 = data["levels"][H4]
    assert sum(run["name"].startswith("native-") for run in h4["pilots"]) >= 3
    assert h4["probe"]["contact"] == 26


def test_chromium_inspector(tmp_path):
    from scripts.kinetix_view import render

    path = tmp_path / "standalone.html"
    path.write_text(render())
    subprocess.run(
        [".venv-player/bin/python", __file__, str(path), str(tmp_path)],
        check=True,
        timeout=40,
    )


def capture(path, out):
    from playwright.sync_api import sync_playwright

    out.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        for name, w, h in (("desktop", 1360, 920), ("mobile", 390, 844)):
            page = browser.new_page(viewport={"width": w, "height": h}, offline=True)
            page.set_default_timeout(3000)
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.on("requestfailed", lambda req: errors.append(req.url))
            page.goto(path.resolve().as_uri())
            assert page.locator("h1").inner_text() == "H4 thrust aim", errors
            assert page.locator("#levels button").count() == 74
            assert page.locator(".cells .win").count() == 40

            def fits(page=page):
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= innerWidth"
                )
                assert not errors, errors

            fits()
            page.screenshot(path=out / (name + ".png"), full_page=True)
            page.locator('[data-view="gpu"]').click()
            assert "Gradients over time" in page.inner_text("#body")
            assert "8 → 28" in page.inner_text("#body")
            assert "native-shac" in page.inner_text("#body")
            assert "32 separate fresh starts" in page.inner_text("#body")
            fits()
            if name == "desktop":
                page.screenshot(path=out / "pilots.png", full_page=True)
            page.locator('[data-view="public"]').click()
            page.locator("#search").fill("one wheel car")
            assert "20 original wins" in page.inner_text("#body")
            assert "CPU wins" in page.inner_text("#body")
            assert "second decisions" in page.inner_text("#body")
            fits()
            page.locator('[data-view="trace"]').click()
            assert "Active body pairs" in page.inner_text("#pairs")
            page.locator("#case").select_option("17")
            assert "Timeout" in page.inner_text("#pairs")
            page.locator('#body [data-id="s/h4_thrust_aim"]').click()
            page.locator("#trace").select_option("idle")
            assert "Hazard" in page.inner_text("#sample")
            page.locator("#scrub").press("Home")
            assert "1 / 25" in page.inner_text("#sample")
            fits()
            page.locator("#filter").select_option("Outside 5 pp")
            assert page.locator("#levels button").count() == 5
            if name == "desktop":
                page.locator('#levels [data-id="l/pr"]').click()
            else:
                page.locator("#choose").select_option("l/pr")
            assert "+24 pp" in page.inner_text("#body")
            fits()
            page.locator("#filter").select_option("GPU probes")
            page.locator('[data-view="gpu"]').click()
            page.locator('#body [data-id="l/mjc_hopper"]').click()
            assert "20.474%" in page.inner_text("#body")
            assert page.locator("img").evaluate("img=>img.naturalWidth") == 1125
            fits()
            page.close()
        browser.close()


if __name__ == "__main__":
    html, output = sys.argv[1:] or ["reports/kinetix.html", "reports/kinetix-view"]
    capture(Path(html), Path(output))
