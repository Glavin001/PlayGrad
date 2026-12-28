"""Exercise all local games through the actual canvas in headless Chromium."""
import json
import subprocess
import sys
import threading
from contextlib import ExitStack
from pathlib import Path


def test_player_games(tmp_path):
    from playgrad import viewer, runtime

    with viewer.server(runtime.AIM, "127.0.0.1", 0) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            subprocess.run([".venv-player/bin/python", __file__, str(tmp_path), "--games",
                            f"http://127.0.0.1:{http.server_port}", *runtime.PLAYER_GAMES],
                           check=True, timeout=60)
        finally:
            http.shutdown()


def player_games(out, url, tasks):
    from playwright.sync_api import sync_playwright
    from PIL import Image

    with sync_playwright() as p:
        chromium = p.chromium.launch()
        page = chromium.new_page(viewport={"width": 1340, "height": 940})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(5000)
        page.goto(url + "/?task=" + tasks[0])
        page.wait_for_selector("#play:enabled")
        for task in tasks:
            game = task.split("/")[1]
            print(game, flush=True)
            if page.locator("#game").input_value() != task:
                with page.expect_navigation():
                    page.select_option("#game", task)
            page.wait_for_selector("#play:enabled")
            assert page.inner_text("#task") == task
            assert page.locator("#agent").is_visible()
            assert page.locator("#policy").input_value()=="player-8"
            assert "16 decisions" in page.inner_text("#pilot")
            page.keyboard.press("d")
            page.wait_for_function("document.querySelector('#frame').value==1")
            assert json.loads(page.inner_text("#last"))["key_hold"] == ["d"]
            page.click("#fork")
            page.get_by_role("button", name="A", exact=True).click()
            page.click("#step")
            page.wait_for_function("document.querySelector('#frame').value==2")
            assert json.loads(page.inner_text("#last"))["key_hold"] == ["a"]
            state = json.loads(page.locator("#snapshot").text_content())
            assert state["game"] == game and state["ticks"] == 24
            if game.endswith("arena"):
                page.locator("canvas").click()
                page.wait_for_function("document.querySelector('#frame').value==3")
                assert json.loads(page.inner_text("#last"))["mouse_click"]["button"] == "left"
            frame = out / (game + ".png")
            page.locator("canvas").screenshot(path=frame)
            with Image.open(frame) as image:
                assert image.convert("RGB").getcolors(20) is None
            assert page.inner_text("#error") == ""
        chromium.close()
        assert not errors, errors


def test_viewer(tmp_path):
    from playgrad import runtime, viewer

    with ExitStack() as stack:
        endpoints = []
        for task in (runtime.AIM, runtime.THRUST, runtime.CRAFT):
            http = stack.enter_context(viewer.server(task, "127.0.0.1", 0))
            endpoints.append(f"http://127.0.0.1:{http.server_port}")
            threading.Thread(target=http.serve_forever, daemon=True).start()
            stack.callback(http.shutdown)
        subprocess.run([".venv-player/bin/python", __file__, str(tmp_path), *endpoints],
                       check=True, timeout=90)


def browser(out, urls):
    from playwright.sync_api import sync_playwright
    from PIL import Image

    with sync_playwright() as p:
        chromium = p.chromium.launch()
        page = chromium.new_page(viewport={"width": 1340, "height": 940})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(15000)
        for name, url, size in zip(("aim", "thrust", "craft"), urls,
                                   ((960, 540), (500, 500), (1280, 720))):
            page.goto(url)
            page.wait_for_selector("#play:enabled")
            page.screenshot(path=out / (name+"-page.png"))
            with page.expect_download() as frame:
                page.click("#png")
            frame.value.save_as(out / (name+".png"))
            with Image.open(out / (name+".png")) as image:
                assert image.size == size
                assert image.convert("RGB").getcolors(20) is None
            if name == "aim":
                page.locator("canvas").click()
            if name == "thrust":
                page.click("#step")
                page.wait_for_selector("#replay:enabled")
                page.click("#compare")
                page.wait_for_selector("#effect:visible")
                assert "Thrust 1" in page.inner_text("#effectValues")
                assert "Move 1" in page.inner_text("#effectValues")
                assert page.input_value("#frame")=="1"
            if name == "craft":
                b = page.locator("canvas").bounding_box()
                for i, (x, y) in enumerate([(698, 239), (270, 239), (177, 243), (1056, 239)]):
                    page.mouse.click(b["x"]+x*b["width"]/1280, b["y"]+y*b["height"]/720)
                    page.wait_for_function(f"document.querySelector('#frame').value=={i+1}")
                assert json.loads(page.locator("#snapshot").text_content())["score"] == 6
            page.wait_for_selector("#replay:enabled")
            page.click("#fork")
            page.click("#step")
            page.wait_for_function("document.querySelector('#frame').value>=2")
            page.select_option("#branches", "0")
            page.click("#replay")
            page.wait_for_function("document.querySelector('#status').textContent==='Paused'")
            with page.expect_download() as trace:
                page.click("#trace")
            data = json.loads(trace.value.path().read_text())
            assert len(data["frames"]) == (5 if name == "craft" else 2)
            page.click("#reset")
            page.wait_for_function("document.querySelector('#frame').max==0")
            if name == "thrust":
                page.click("#play")
                page.wait_for_function("document.querySelector('#status').textContent==='Goal'")
                assert json.loads(page.locator("#snapshot").text_content())["step"] == 26
            if name == "aim":
                b = page.locator("canvas").bounding_box()
                page.mouse.move(b["x"]+.2*b["width"], b["y"]+.5*b["height"])
                page.mouse.down()
                page.mouse.move(b["x"]+.515*b["width"], b["y"]+.403*b["height"])
                page.mouse.up()
                page.locator("canvas").click()
                page.wait_for_function("JSON.parse(document.querySelector('#snapshot').textContent).hits===1")
            assert page.inner_text("#error") == ""
        for task, field, expected in (("player1/base_3d_aim", "hits", 1),
                                      ("kinetix/s/h4_thrust_aim", "event", 1),
                                      ("player1/base_2d_ui_crafting", "score", 6)):
            with page.expect_navigation():
                page.select_option("#game", task)
            page.wait_for_selector("#agent:enabled")
            assert page.inner_text("#task") == task
            page.click("#step")
            page.wait_for_selector("#replay:enabled")
            page.click("#agent")
            page.wait_for_selector("#agent:enabled")
            assert page.inner_text("#error") == ""
            assert page.locator("#branches").input_value() == "1"
            state = json.loads(page.locator("#snapshot").text_content())
            assert state[field] == expected, state
            page.screenshot(path=out / (field+"-pilot.png"))
            page.select_option("#branches", "0")
            assert page.locator("#frame").get_attribute("max") == "1"
        assert page.request.post(urls[0]+"/agent", data={"task": "unknown", "state": {}}).status == 400
        with page.expect_navigation():
            page.select_option("#game", "player1/base_2d_aim")
        page.wait_for_selector("#play:enabled")
        page.screenshot(path=out / "gallery-page.png")
        box = page.locator("canvas").bounding_box()
        state = json.loads(page.locator("#snapshot").text_content())
        x, y = state["target"]
        page.mouse.click(box["x"]+x*box["width"]/1138, box["y"]+y*box["height"]/640)
        page.wait_for_function("document.querySelector('#frame').value==1")
        hit = json.loads(page.locator("#snapshot").text_content())
        assert hit["hits"] == hit["shots"] == 1 and hit["score"] > 1.09
        assert hit["target"] != state["target"]
        page.mouse.click(box["x"]+5, box["y"]+5, button="right")
        page.wait_for_function("document.querySelector('#frame').value==2")
        miss = json.loads(page.locator("#snapshot").text_content())
        assert miss["hits"] == 1 and miss["shots"] > 2
        assert miss["score"] == hit["score"]
        assert page.inner_text("#error") == ""
        if Path("reports/pilot/aim2d/evaluation.json").exists():
            page.click("#agent")
            page.wait_for_selector("#agent:enabled")
            assert page.inner_text("#error") == ""
            pilot = json.loads(page.locator("#snapshot").text_content())
            assert pilot["shots"] == 1
            page.screenshot(path=out / "gallery-pilot.png")
        else:
            assert page.locator("#policy").input_value()=="player-8"
        assert page.locator("#levels option").count() == 73
        for name in ("m/h3_car_thrust", "l/hard_cartpole_wheels"):
            with page.expect_navigation():
                page.select_option("#game", "kinetix/"+name)
            page.wait_for_selector("#play:enabled")
            assert page.locator("#agent").is_visible()==Path("reports/level-epochs/evaluation.json").is_file()
            assert page.locator("#limitations").is_visible()
            assert page.locator(".binding input").count() == 6
            page.locator(".binding input").nth(0).press("Home")
            page.locator(".binding input").nth(4).press("End")
            page.click("#step")
            page.wait_for_selector("#replay:enabled")
            assert json.loads(page.inner_text("#last")) == [-1, 0, 0, 0, 1, 0]
            assert json.loads(page.locator("#snapshot").text_content())["step"] == 1
            page.screenshot(path=out / (name.split("/")[-1]+"-page.png"))
            assert page.inner_text("#error") == ""
        chromium.close()
        assert not errors, errors


if __name__ == "__main__":
    if sys.argv[2] == "--games":
        player_games(Path(sys.argv[1]), sys.argv[3], sys.argv[4:])
    else:
        browser(Path(sys.argv[1]), sys.argv[2:])
