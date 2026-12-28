"""Public decision, branch and policy contracts. No cloud, SDK, or live learner."""

import base64
import csv
import json
import subprocess
import sys
import threading
from contextlib import closing, contextmanager
from hashlib import sha256
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path


@contextmanager
def server():
    from playgrad import runtime, viewer

    with viewer.server(runtime.THRUST, "127.0.0.1", 0) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            yield f"127.0.0.1:{http.server_port}"
        finally:
            http.shutdown()


def decisions(host, folder):
    from playgrad import runtime
    from playgrad.compare import idle

    def post(route, **values):
        with closing(HTTPConnection(host, timeout=20)) as http:
            http.request(
                "POST",
                route,
                json.dumps({"task": task, **values}),
                {"Content-Type": "application/json"},
            )
            response = http.getresponse()
            result = json.load(response)
            assert response.status == 200, (task, route, result)
            return result

    tasks = sorted([*runtime.LEVELS, *runtime.TASKS])
    assert len(set(tasks)) == len(tasks) == 90
    with (folder / "decisions.csv").open("w", newline="") as handle:
        rows = csv.writer(handle, lineterminator="\n")
        rows.writerow(
            [
                "task",
                "policy",
                "decision",
                "return",
                "wait_return",
                "active_slopes",
                "stable",
                "first_event_difference",
                "actor_sha256",
            ]
        )
        for task in tasks:
            choice = "player-8" if task.startswith("player1/") else "local-ppo"
            root = post("/reset", seed=42)
            first = post("/agent", policy=choice, state=root)["action"]
            s = post("/step", state=root, action=first)
            # Some levels could end immediately. Use their last actionable frame.
            ended = s["terminated"] or s["truncated"]
            parent = root if ended else s
            a = post("/agent", policy=choice, state=parent)["action"]
            selected = post("/step", state=parent, action=a)
            post("/step", state=parent, action=idle(task))
            effect = post("/compare", state=parent, action=a)
            assert a == post("/agent", policy=choice, state=parent)["action"]
            assert selected == post("/step", state=parent, action=a)
            assert effect["comparison"]["steps"] <= 4
            assert effect["selected"]["steps"] <= 4
            assert (
                effect["delta"]
                == effect["selected"]["reward"] - effect["comparison"]["reward"]
            )
            assert effect["changed"] == (effect["first_change"] is not None)
            slopes = effect["slopes"]
            directory = (
                Path("reports/player-epoch")
                if choice == "player-8"
                else Path("reports/level-epochs") / task
            )
            rows.writerow(
                [
                    task,
                    choice,
                    1 if ended else 2,
                    effect["selected"]["reward"],
                    effect["comparison"]["reward"],
                    len(slopes),
                    sum(r["status"] == "stable" for r in slopes),
                    effect["first_change"],
                    sha256(
                        (directory / "ckpt/actor_000008.npz").read_bytes()
                    ).hexdigest(),
                ]
            )


def test_all_saved_actors(tmp_path):
    with server() as host:
        decisions(host, tmp_path)


def test_comparison_both_sides():
    from playgrad.compare import comparison
    from playgrad.runtime import THRUST, reset

    root = reset(THRUST)
    controls = [[0, 0, 0, 0, x, 0] for x in (0.2, 0.35)]
    left = comparison(THRUST, root, *controls)
    right = comparison(THRUST, root, *controls[::-1])
    assert left["slopes"] == right["other_slopes"]
    assert left["other_slopes"] == right["slopes"]
    assert left["slopes"][0]["status"] == "stable"
    assert left["alternative"] == controls[1]


def test_rgb_rejects_hidden_inputs_and_wrong_sizes():
    import pytest

    from playgrad import runtime
    from playgrad.viewer import rgb_action

    raw = base64.b64encode(bytes(125 * 125 * 3)).decode("ascii")
    data = {"task": runtime.THRUST, "policy": "rgb", "rgb": [raw]}
    for change in (
        {"state": {}},
        {"q": []},
        {"seed": 42},
        {"target": [0, 0]},
        {"rgb": []},
        {"rgb": [raw] * 8},
        {"rgb": [raw[:-4]]},
        {"rgb": ["!!"]},
        {"task": runtime.AIM2D},
    ):
        with pytest.raises(ValueError):
            rgb_action({**data, **change})


def browser(host, folder):
    from PIL import Image
    from playwright.sync_api import sync_playwright

    def evidence(key, rows):
        summary[key] = {
            "task": calls[0]["task"],
            "steps": len(rows) - 1,
            "event": rows[-1]["state"].get("event"),
            "hits": rows[-1]["state"].get("hits"),
            "score": rows[-1]["state"]["score"],
            "rgb_sha256": [
                sha256(base64.b64decode(body["rgb"][-1])).hexdigest() for body in calls
            ],
            "actions": [row["action"] for row in rows[1:]],
        }

    def scrub(value):
        page.locator("#frame").evaluate(
            "(slider,n)=>{slider.value=n;slider.dispatchEvent(new Event('input'))}",
            value,
        )

    def trace():
        with page.expect_download() as file:
            page.click("#trace")
        return json.loads(file.value.path().read_text())["frames"]

    def run(button):
        page.click("#" + button)
        page.wait_for_selector("#agent:enabled")
        assert not page.inner_text("#error")

    def watch(request):
        if request.url.endswith("/agent"):
            calls.append(request.post_data_json)

    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 990})
        errors = []
        calls = []
        summary = {
            "seed": 42,
            "actor_sha256": sha256(
                Path("reports/visual-native/actor.npz").read_bytes()
            ).hexdigest(),
        }
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", watch)
        page.set_default_timeout(18000)
        page.goto("http://" + host)
        page.wait_for_selector("#agent:enabled")
        page.select_option("#policy", "rgb")
        assert page.input_value("#camera") == "4"
        run("agent")
        h4 = trace()
        assert h4[-1]["state"]["event"] == 1, h4[-1]
        assert len(calls) == len(h4) - 1
        for t, body in enumerate(calls):
            assert set(body) == {"task", "policy", "rgb"} and body["policy"] == "rgb"
            assert len(body["rgb"]) == min(t + 1, 7)
            assert len(base64.b64decode(body["rgb"][-1])) == 125 * 125 * 3
            image = page.request.post(
                "http://" + host + "/camera",
                data={"state": h4[t]["state"], "downscale": 4},
            ).json()
            with Image.open(BytesIO(base64.b64decode(image["png"]))) as frame:
                assert frame.convert("RGB").tobytes() == base64.b64decode(
                    body["rgb"][-1]
                )
        evidence("thrust", h4)
        length = len(calls)
        scrub(7)
        run("resumeAgent")
        assert trace() == h4
        assert calls[length:] == calls[7:length]
        # Change a single command. The same prefix now has two candidate siblings.
        scrub(7)
        page.click("#fork")
        page.locator("#power").evaluate(
            "slider=>{slider.value=80;slider.dispatchEvent(new Event('input'))}"
        )
        page.click("#step")
        page.wait_for_function("document.querySelector('#frame').value==='8'")
        page.click("#compare")
        page.wait_for_selector("#effect:visible")
        assert page.locator("#against option").count() == 3
        assert page.inner_text("#effectValues").count("Thrust 1") == 2
        assert page.input_value("#against") == "0"
        page.select_option("#against", "1")
        page.wait_for_selector("#effect:visible")
        assert "Agent 1" in page.inner_text("#effectValues")
        page.locator("article").screenshot(path=folder / "fork.png")
        page.select_option("#against", "wait")
        page.wait_for_selector("#effect:visible")
        assert "clamp boundary" in page.inner_text("#effectValues")
        page.select_option("#branches", "0")
        assert trace() == h4
        scrub(7)
        page.select_option("#policy", "local-ppo")
        run("resumeAgent")
        resumed = trace()
        assert resumed[:8] == h4[:8]
        assert len(resumed) == 8 + 16
        assert all(row["policy"] == "local-ppo" for row in resumed[8:])
        page.select_option("#branches", "0")
        assert trace() == h4
        assert (
            page.request.post(
                "http://" + host + "/agent", data={**calls[0], "state": {}}
            ).status
            == 400
        )
        calls.clear()
        page.set_viewport_size({"width": 390, "height": 850})
        page.goto("http://" + host + "/?task=player1/base_2d_aim")
        page.wait_for_selector("#agent:enabled")
        page.select_option("#policy", "rgb")
        run("agent")
        gallery = trace()
        assert len(calls) == len(gallery) - 1 == 4
        assert gallery[-1]["state"]["hits"] == 4, gallery[-1]
        evidence("gallery", gallery)
        for body in calls:
            assert set(body) == {"task", "policy", "rgb"} and len(body["rgb"]) == 1
            assert len(base64.b64decode(body["rgb"][0])) == 224 * 126 * 3
        scrub(2)
        run("resumeAgent")
        assert trace()[:5] == gallery
        assert calls[4:6] == calls[2:4]
        scrub(3)
        page.click("#compare")
        page.wait_for_selector("#effect:visible")
        page.select_option("#against", "wait")
        page.wait_for_selector("#effect:visible")
        assert "first differ on decision 1" in page.inner_text("#explanation")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.locator("section").screenshot(path=folder / "gallery.png")
        (folder / "rgb.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        assert not errors, errors
        browser.close()


def inspect(host, folder):
    subprocess.run(
        [".venv-player/bin/python", __file__, "--browser", host, str(folder)],
        check=True,
        timeout=75,
    )


def test_fork_and_pixels(tmp_path):
    with server() as host:
        inspect(host, tmp_path)


if __name__ == "__main__":
    if sys.argv[1] == "--browser":
        browser(sys.argv[2], Path(sys.argv[3]))
    else:
        folder = Path(sys.argv[1])
        folder.mkdir(parents=True, exist_ok=False)
        with server() as host:
            inspect(host, folder)
            decisions(host, folder)
