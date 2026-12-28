"""Capture and interactively inspect paired reset observations in offline Chromium."""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

from playgrad.files import read


def main(root):
    cards = []
    for task in read(root / "capture.json"):

        def card(k, task=task):
            return f'<a href="{k}/{task}.png"><img alt="{k} {task}" src="{k}/{task}.png"></a>'

        cards.append(
            f'<section id="{task}" class="{task.split("/")[0]}"><h2>{task}</h2><div class="full">{card("native")}{card("viewer")}</div><div class="low">{card("rl")}{card("training")}</div></section>'
        )
    content = (
        """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PlayGrad · Paired observations</title>
<style>
* {box-sizing:border-box}body{background:#eff3f6;color:#152137;font:14px system-ui,sans-serif;margin:0}
header{position:sticky;top:0;background:#17243b;color:white;padding:12px 3%;z-index:2}
h1{font-size:20px;margin:0 0 6px}h2{font-size:13px;margin:0;padding:12px;overflow-wrap:anywhere}
header p{margin:0 0 8px;color:#c9d5eb;font-size:13px}button,input,select{border:0;border-radius:6px;padding:7px 10px;margin:2px}
button{cursor:pointer}main{max-width:1540px;display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,435px),1fr));gap:10px;padding:12px;margin:auto}
section{border-radius:9px;background:white;overflow:hidden;scroll-margin-top:145px}
section div{display:grid;grid-template-columns:1fr 1fr;align-items:center;justify-items:center;gap:2px}
img{width:100%;display:block}.low{padding:8px}.low img{width:auto;max-width:100%}
.lowonly .full,.fullonly .low{display:none}#count{font-size:12px}
</style>
<header><h1>PlayGrad · Archived rendering check</h1>
<p>Original on the left · PlayGrad on the right. Full renders above, lower-resolution inputs below. Open any image for its actual dimensions.</p>
<input id="term" type="search" placeholder="Filter by task" aria-label="Filter by task">
<select id="family" aria-label="Suite"><option value="">Both suites</option><option value="player1">Player-1</option><option value="kinetix">Kinetix</option></select>
<select id="scale" aria-label="Resolution"><option value="">All sizes</option><option value="fullonly">Full size</option><option value="lowonly">Training size</option></select>
<span id="count"></span></header><main>"""
        + "".join(sorted(cards, key=lambda x: "kinetix" in x))
        + """</main><script>
const g=id=>document.getElementById(id);
function filter(){
  let n=0;
  for(let s of document.querySelectorAll('section')){
    s.hidden=!s.id.includes(g('term').value.toLowerCase())||!s.id.startsWith(g('family').value);
    if(!s.hidden)n++;
  }
  document.body.className=g('scale').value;
  g('count').textContent=n+' tasks';
}
document.oninput=filter;filter();
</script>"""
    )
    file = root / "index.html"
    file.write_text(content)
    with sync_playwright() as api:
        browser = api.chromium.launch(args=["--disable-gpu"])
        page = browser.new_page(offline=True, viewport={"width": 1200, "height": 850})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(file.resolve().as_uri())
        assert page.evaluate("[...document.images].every(x=>x.naturalWidth>0)")
        assert page.locator("section:visible").count() == 90
        page.select_option("#family", "player1")
        page.select_option("#scale", "fullonly")
        assert page.locator("section:visible").count() == 16
        page.screenshot(path=root / "player.png", full_page=True)
        page.select_option("#family", "kinetix")
        page.select_option("#scale", "")
        page.fill("#term", "h4")
        assert page.locator("section:visible").count() > 0
        page.screenshot(path=root / "kinetix.png", full_page=True)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
