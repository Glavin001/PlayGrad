"""Headless replay check in the isolated browser environment."""
from pathlib import Path
import subprocess
import sys


def test_edge_browser(tmp_path):
    subprocess.run([".venv-player/bin/python", __file__, str(tmp_path/"edge.png")], check=True, timeout=25)


def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as api:
        browser = api.chromium.launch()
        page = browser.new_page(viewport={"width": 1250, "height": 890})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.set_default_timeout(3000)
        page.goto(Path("reports/edge.html").resolve().as_uri())
        page.screenshot(path=sys.argv[1], full_page=True)
        assert page.locator("canvas").count() == 4
        assert page.locator(".cross").count() == 1
        assert "0.483" in page.locator(".cross").inner_text()
        page.get_by_role("button", name="0.38").click()
        assert "0.633" in page.locator(".cross").inner_text()
        page.get_by_role("button", name="Rolling").click()
        assert page.locator(".cross").count() == 4
        page.get_by_role("button", name="Blocked").click()
        assert page.locator(".cross").count() == 0
        page.locator("#reset").click()
        page.locator("#play").click()
        page.wait_for_function("document.getElementById('scrub').valueAsNumber > 2")
        page.locator("#probe").click()
        assert page.locator("#scrub").input_value() == "24"
        page.set_viewport_size({"width": 375, "height": 780})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert not errors
        browser.close()


if __name__ == "__main__":
    browser()
