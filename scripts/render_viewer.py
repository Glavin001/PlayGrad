"""Exercise the public viewer drawing code and RGB adapter at the default reset."""

import base64
import json
import shutil
import subprocess
import sys
from pathlib import Path

from playgrad.files import read, sha, write
from playgrad.pixels import JS, ROOT, SIZE, config, scene_for


def worker(out):
    from PIL import Image
    from playwright.sync_api import sync_playwright

    index = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(
            args=["--disable-gpu", "--disable-background-networking"]
        )
        page = browser.new_page(offline=True, service_workers="block")
        page.route("**/*", lambda r: r.abort())
        page.set_content('<canvas data-public="true"></canvas>')
        library = (
            (ROOT / "viewer.html")
            .read_text()
            .split("<script>", 1)[1]
            .split("function draw(){", 1)[0]
        )
        page.add_script_tag(content=library)
        for pkg in ("twod", "threed"):
            page.add_script_tag(content=(ROOT / pkg / "renderer.js").read_text())
        for task, job in json.load(sys.stdin).items():
            paths = {
                k: out / k / (task + ".png")
                for k in ("viewer", "native", "training", "rl")
            }
            for path in paths.values():
                path.parent.mkdir(parents=True, exist_ok=True)
            small = page.evaluate(JS, job)[0]
            Image.frombytes("RGB", (SIZE, SIZE), base64.b64decode(small)).save(
                paths["training"]
            )
            canvas = page.evaluate("canvas.toDataURL()")
            paths["viewer"].write_bytes(base64.b64decode(canvas.split(",")[1]))
            if task.startswith("player1/"):
                stem = task.split("/")[1]
                source = read("fixtures/player.json")[stem][0]
                assert source["time"] == 0
                shutil.copyfile(Path("fixtures") / source["image"], paths["native"])
                # Baseline for the same full-frame 96 x 96 training transform.
                small = page.evaluate(
                    """async url=>{
                    const img=new Image();
                    img.src=url;await img.decode();
                    const dst=document.createElement('canvas');
                    dst.width=dst.height=96;
                    const pen=dst.getContext('2d');
                    pen.imageSmoothingQuality='high';
                    pen.drawImage(img,0,0,96,96);
                    return dst.toDataURL();
                }""",
                    "data:image/png;base64,"
                    + base64.b64encode(paths["native"].read_bytes()).decode(),
                )
                paths["rl"].write_bytes(base64.b64decode(small.split(",")[1]))
            if task.endswith("ui_crafting"):
                write(out / "ui.json", page.evaluate("regions"))
            job["states"][0].update(score=-123.45, reward=999, rng=111)
            page.evaluate(JS, job)
            index[task] = {
                "sha256": {k: sha(f) for k, f in paths.items()},
                "metadata_invariant": canvas == page.evaluate("canvas.toDataURL()"),
                "browser": browser.version,
            }
        browser.close()
    write(out / "capture.json", index)


def main(out):
    from playgrad import runtime

    jobs = {
        task: {
            "config": config(task),
            "states": [runtime.reset(task, seed=42)],
            "scene": scene_for(task),
            "book": False,
        }
        for task in sorted((*runtime.TASKS, *runtime.LEVELS))
    }
    subprocess.run(
        [".venv-player/bin/python", __file__, out, "--worker"],
        input=json.dumps(jobs, allow_nan=False),
        text=True,
        check=True,
    )


if __name__ == "__main__":
    (worker if "--worker" in sys.argv else main)(Path(sys.argv[1]))
