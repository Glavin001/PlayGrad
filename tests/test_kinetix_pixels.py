"""Native calibration for Kinetix pixels plus an end-to-end inspector round trip."""

import json
import subprocess
import sys
import threading
from pathlib import Path

from PIL import Image

from playgrad.files import read
from playgrad.physics import load

if __name__ != "__main__":
    # The isolated browser interpreter has Playwright but no numeric stack.
    import numpy as np
    import pytest

    from playgrad.kinetix_pixels import Camera


def test_named_resets():
    for level in read("locks/inventory.json")["kinetix"]:
        scene = load(level)
        for scale, key in [(1, "native"), (4, "rl")]:
            camera = Camera(scene, downscale=scale)
            state = {"step": 0, "q": camera.poses[camera.slots].ravel()}
            with Image.open(f"reports/render/{key}/kinetix/{level}.png") as original:
                np.testing.assert_array_equal(camera.rgb(state), original, err_msg=level)


def test_pixels_api(tmp_path):
    from playgrad import observations, runtime

    task = "kinetix/m/arm_left"
    sim = runtime.level(task)
    state, _ = observations.observed_step(sim, sim.reset(), 9)
    out = tmp_path / "camera.npz"
    shapes = observations.export(task, "pixels", out, 9)
    assert shapes == {"image": (125, 125, 3), "timestamp_s": (), "global_info": (1,), "pixels": (96, 96, 3)}
    camera = Camera(sim.scene)
    with np.load(out, allow_pickle=False) as data:
        expected = camera.rgb(state)
        actual = np.rint(data["image"].transpose(1, 0, 2)[::-1] * 255).astype("uint8")
        np.testing.assert_array_equal(expected, actual)
        assert data["image"].dtype == np.float32 and data["timestamp_s"] == 1 / 30
        assert data["global_info"][0] == np.float32(sim.scene["env_state"]["gravity"][1] / 10)
    other = {**state, "score": 123456, "reward": 5, "rng": -1, "contacts": []}
    np.testing.assert_array_equal(camera.frames([state, other]), np.stack([expected] * 2))
    with pytest.raises(ValueError):
        camera.rgb(dict(state, q=[0]))
    with pytest.raises(ValueError):
        camera.rgb(dict(state, v=np.full_like(state["v"], np.nan)))


def test_chromium_viewer(tmp_path):
    from playgrad import runtime, viewer

    with viewer.server(runtime.THRUST, "127.0.0.1", 0) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            subprocess.run(
                [
                    ".venv-player/bin/python",
                    __file__,
                    str(tmp_path),
                    f"http://127.0.0.1:{http.server_port}",
                ],
                check=True,
                timeout=70,
            )
        finally:
            http.shutdown()
    cases = read(tmp_path / "cases.json")
    assert len(cases) == 12
    for row in cases:
        cam = Camera(load(row["level"]), downscale=row["scale"])
        with Image.open(tmp_path / row["frame"]) as downloaded:
            np.testing.assert_array_equal(downloaded.convert("RGB"), cam.rgb(row["state"]))


def browser(out, url):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--disable-gpu", "--disable-background-networking"])
        page = browser.new_page(viewport={"width": 1380, "height": 950})
        page.route("**/*", lambda r: r.continue_() if r.request.url.startswith(url + "/") else r.abort())
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(10000)
        cases = []
        for level in ("s/h4_thrust_aim", "m/arm_left", "l/car_launch"):
            page.goto(url + "/?task=kinetix/" + level)
            page.wait_for_selector("#camera:enabled")
            for scale in (1, 4):
                page.select_option("#camera", str(scale))
                for step in (0, 1):
                    if step:
                        page.click("#step")
                    page.wait_for_function(
                        """([width,time])=>{
                        const c=document.querySelector("canvas");
                        return c.width===width && Number(c.dataset.timestamp)===time &&
                               !document.querySelector("#png").disabled;
                    }""",
                        arg=[500 // scale, step / 30],
                    )
                    assert not errors, errors
                    state = json.loads(page.text_content("#snapshot"))
                    assert state["step"] == step
                    path = f"frame{len(cases)}.png"
                    with page.expect_download() as dl:
                        page.click("#png")
                    dl.value.save_as(out / path)
                    cases.append({"frame": path, "level": level, "state": state, "scale": scale})
                    if level == "m/arm_left" and step == 1:
                        page.screenshot(path=out / f"inspector-{scale}.png")
                page.click("#reset")
                page.wait_for_function("document.querySelector('canvas').dataset.timestamp==='0'")
            page.select_option("#camera", "0")
            assert page.locator("canvas").evaluate("c=>c.width===500&&!c.dataset.timestamp")
            assert not page.inner_text("#error")
        assert not errors
        (out / "cases.json").write_text(json.dumps(cases))
        browser.close()


if __name__ == "__main__":
    browser(Path(sys.argv[1]), sys.argv[2])


def test_archived_rgb_transfer_and_planar_replay():
    from playgrad.files import sha

    base = Path("reports/kinetix-camera")
    original = [
        json.loads(s) for s in Path("reports/visual-native/h4-actor.jsonl").read_text().splitlines()
    ]
    assert len(original) == 101 and sum(row["steps"] for row in original) == 2626
    for name in ["transfer", "planar"]:
        path = base / name
        result = read(path / "result.json")
        assert sha(path / "h4.jsonl") == result["rollouts_sha256"]
        for file, digest in result["inputs"].items():
            if file.startswith("reports/visual-native/"):
                assert sha(file) == digest
        current = [json.loads(s) for s in (path / "h4.jsonl").read_text().splitlines()]
        changed = []
        for i, (ref, row) in enumerate(zip(original, current, strict=True)):
            for k in ["named", "gap", "vx", "event", "steps"]:
                assert row[k] == ref[k]
            assert row["event"] == 1 and len(row["actions"]) == row["steps"]
            if ref["rgb_sha256"] != row["rgb_sha256"]:
                changed.append(i)
            if name == "planar":
                assert [round(a, 7) for a in row["actions"]] == ref["actions"]
                assert abs(row["return"] - ref["return"]) < 1.45e-7
        assert changed == result["metrics"]["different_rgb_sha256"]
        assert changed == ([] if name == "planar" else list(range(101)))
        assert result["metrics"]["changed_events_from_inspector"] == [90]


def test_sequential_joint_marker_reconstruction():
    """A later correction moves the middle body after the first marker was cached."""
    camera = Camera(load("l/mjc_hopper"))
    camera.bodies = [{"inverse_mass": m} for m in (1, 2, 0)]
    camera.slots = [0, 1]
    camera.joints = [
        {"a_index": a, "b_index": b, "a_relative_pos": [0, 0], "b_relative_pos": [0, 0]}
        for a, b in ((0, 1), (1, 2))
    ]
    camera.joint_correction = np.float32(0.5)
    # Start at x=(0,3,4). Correct the first separation to 1.5, then
    # move the middle body halfway from x=2 toward the fixed body.
    poses = np.float32([[0.5, 0, 0], [3, 0, 0], [4, 0, 0]])
    snapshot = poses.copy()
    centers = camera._joint_centers(poses, {"step": 1, "v": np.zeros(6)})
    np.testing.assert_array_equal(list(centers), [[1, 0], [4, 0]])
    np.testing.assert_array_equal(poses, snapshot)


def test_all_kinetix_motion_and_occlusion_probes():
    from playgrad.files import sha
    from scripts.kinetix_camera import CASES, difference, display, state_from

    base = Path("reports/kinetix-camera")
    data = read(base / "measurements.json")
    assert sha(base / "probes.npz") == data["probes_sha256"]
    levels = read("locks/inventory.json")["kinetix"]
    assert set(levels) == set(data["records"])
    exceptions = {}
    with np.load(base / "probes.npz", allow_pickle=False) as probes:
        for name in levels:
            full = Camera(load(name), downscale=1)
            rl = Camera(load(name))
            for case in CASES:
                prefix = f"{name}/{case}/"
                row = data["records"][name][case]
                probe = {
                    key: probes[prefix + key]
                    for key in ("pose", "velocity", "step", "rgb", "image", "global_info", "seconds")
                }
                state = state_from(probe, full)
                obs = rl.observation(state)
                assert obs["timestamp_s"] == probe["seconds"]
                np.testing.assert_array_equal(obs["global_info"], probe["global_info"])
                np.testing.assert_allclose(obs["image"], probe["image"], atol=1e-7, rtol=0)
                np.testing.assert_array_equal(display(probe["image"]), rl.rgb(state))
                delta = difference(probe["rgb"], full.rgb(state))
                assert all(row["full"][k] == v for k, v in delta.items())
                if delta["different_pixels"]:
                    exceptions[name, case] = delta["different_pixels"]
    assert not exceptions
    for key in ("training", "full"):
        record = data["summary"][key]["all"]
        assert record["identical"] == record["cases"] == 370
        assert record["roles"]["p95"] == record["visibility_disagreements"] == 0
        assert record["roles"]["both"] == 1084 and record["roles"]["expected"] == 1120
