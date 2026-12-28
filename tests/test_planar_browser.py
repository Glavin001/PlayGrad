"""Test the real browser export across a physics change and fork."""
import json
import subprocess
import sys
import threading


def test_planar_export(tmp_path):
    from playgrad import viewer, runtime
    trace = tmp_path/"branch.json"
    with viewer.server(runtime.THRUST, "127.0.0.1", 0) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            subprocess.run([".venv-player/bin/python", __file__, str(trace),
                            f"http://127.0.0.1:{http.server_port}"], check=True, timeout=70)
        finally:
            http.shutdown()
    data = json.loads(trace.read_text())
    frames = data["frames"]
    assert data["branch"] == 1 and len(frames) == 3
    assert all(row["state"]["backend"] == runtime.PLANAR for row in frames)
    restored = runtime.replay(data["task"], frames[0]["state"], [r["action"] for r in frames[1:]])
    assert restored == [r["state"] for r in frames[1:]]


if __name__ == "__main__":
    from playwright.sync_api import sync_playwright
    with sync_playwright() as client:
        browser = client.chromium.launch()
        page = browser.new_page()
        page.goto(sys.argv[2])
        page.wait_for_selector("#play:enabled")
        assert page.input_value("#physics") == "mujoco_cpu"
        with page.expect_navigation():
            page.select_option("#physics", "mujoco_cpu_planar")
        page.wait_for_selector("#play:enabled")
        assert page.input_value("#physics") == "mujoco_cpu_planar"
        page.click("#step")
        page.wait_for_selector("#replay:enabled")
        page.click("#fork")
        page.click("#step")
        page.wait_for_function("document.querySelector('#frame').value=='2'")
        page.click("#compare")
        page.wait_for_selector("#effect:visible")
        with page.expect_download() as download:
            page.click("#trace")
        download.value.save_as(sys.argv[1])
        browser.close()
