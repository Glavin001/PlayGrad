"""Check the offline checkpoint inspector against recorded evaluation counts."""
from pathlib import Path
import json


def test_chart():
    import subprocess
    from scripts.critic_view import dataset
    rows = dataset()
    assert [r["wins"] for r in rows]==[sum(e==1 for e in r["events"]) for r in rows]
    assert all(len(r["gradients"])==4 for r in rows[1:])
    subprocess.run([".venv-player/bin/python",__file__],check=True,timeout=45)


if __name__=="__main__":
    from playwright.sync_api import sync_playwright
    root=Path("reports")
    stages=json.loads((root/"critic-audit/dense.json").read_text())["stages"]
    with sync_playwright() as p:
        browser=p.chromium.launch()
        page=browser.new_page()
        errors=[]
        page.on("pageerror",lambda exc:errors.append(str(exc)))
        page.goto((root/"critic.html").resolve().as_uri())
        for w in (390,1280):
            page.set_viewport_size({"width":w,"height":820})
            for u in (128,160,256):
                page.locator(f"[data-i='{u}']").click()
                assert page.locator("#idx").inner_text()==str(u)
                assert page.locator("#native strong").first.inner_text()==f'{stages[u]["fresh"]["successes"]} / 32'
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            page.locator("#slider").press("Home")
            assert page.locator("#idx").inner_text()=="0"
            page.locator("#next").click()
            assert page.locator("#idx").inner_text()=="1"
            page.locator("#map").click()
            assert 126<=int(page.locator("#idx").inner_text())<=130
        browser.close()
        assert not errors,errors
