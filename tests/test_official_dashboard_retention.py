"""Verify the published handoffs against the original-game diagnostic."""
from pathlib import Path
from shutil import copyfile

from playwright.sync_api import sync_playwright

from scripts.official_dashboard import build, cartpole_retention, render


def test_unverified_archive_is_hidden(tmp_path):
    assert cartpole_retention(tmp_path) is None
    for path in ("families/retention/branch.json", "families/retention/cartpole.json",
                 "families/cartpole/motion/motion.svg", "results/transfer-cartpole-001/native-curve.json"):
        (tmp_path/path).parent.mkdir(parents=True, exist_ok=True)
        copyfile(Path("reports/official")/path, tmp_path/path)
    assert cartpole_retention(tmp_path)
    (tmp_path/"families/retention/branch.json").write_text('{"unverified":true}')
    assert cartpole_retention(tmp_path) is None


def test_handoffs_and_statistics(tmp_path):
    result = build(tmp_path)
    result["retention"] = cartpole_retention(Path("reports/official"))
    html = tmp_path/"results.html"
    html.write_text(render(result))
    with sync_playwright() as browser:
        chromium = browser.chromium.launch()
        for width in (360, 1280):
            page = chromium.new_page(offline=True, viewport=dict(width=width, height=860))
            errors = []
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.set_default_timeout(4000)
            page.goto(html.as_uri()+"#retention")
            assert page.locator("#retentionLink").is_visible()
            assert "Goal at decision 65" in page.inner_text("#prefixResult")
            page.locator("#prefix").press("ArrowRight")
            assert "Floor at decision 50" in page.inner_text("#prefixResult")
            page.select_option("#lead", "1220")
            assert "Goal at decision 77" in page.inner_text("#prefixResult")
            page.locator("#prefix").press("ArrowLeft")
            assert "Floor at decision 91" in page.inner_text("#prefixResult")
            controls = page.locator("#components select")
            for row in result["retention"]["components"]:
                for i in range(3):
                    controls.nth(i).select_option(str(row[i]))
                event = "Goal" if row[3] == "goal" else "Floor"
                assert page.inner_text("#swapResult") == f"{event} at decision {row[4]}"
            page.click("#retention summary")
            page.wait_for_function("document.querySelector('#cartMotion').naturalWidth > 0")
            assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
            assert not errors
            page.close()
        chromium.close()
