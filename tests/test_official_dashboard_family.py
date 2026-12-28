"""Offline controls, actor identity and source frames for the native family replays."""

import base64
import io
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from playgrad.files import read, write
from playgrad.kinetix_pixels import Camera
from playgrad.physics import load
from scripts.official_dashboard import build, render
from scripts.official_playback import playback

ROOT = Path("reports").resolve()
SRC = ROOT / "official"
CONTACTS = SRC / "families/contacts"
JOB = "transfer-cartpole-001"
SCORES = SRC / "results" / JOB


def test_archive_and_nominal_selection(tmp_path):
    src = tmp_path / "official"
    (tmp_path / "modal").symlink_to(ROOT / "modal")
    item = src / "families/contacts" / f"{JOB}.json"
    assert playback(src, SCORES) is None  # results arrive before motion
    record = read(CONTACTS / item.name)
    record["rows"][0]["motion_sha256"] = "0" * 64
    write(item, record)
    (item.parent / JOB).symlink_to(CONTACTS / JOB)
    with pytest.raises(ValueError, match="Original archive changed"):
        playback(src, SCORES)
    write(item, read(CONTACTS / item.name))
    source = src / JOB
    gap = read(SCORES / "transfer-gap.json")
    gap["selection"]["peak"] = gap["selection"]["final"]
    write(source / "transfer-gap.json", gap)
    (source / "native-curve.json").symlink_to(SCORES / "native-curve.json")
    with pytest.raises(ValueError, match="nominal ranking"):
        playback(src, source)


def check_frame(track, camera, path):
    w, h = camera.size
    picture = Image.open(io.BytesIO(base64.b64decode(track["png"])))
    with np.load(path, allow_pickle=False) as data:
        assert track["contact"] == [False] + (data["contacts"] > 0).tolist()
        for step in (0, track["n"] // 2, track["n"]):
            image = camera.rgb({"q": data["q"][step], "v": data["v"][step], "step": step})
            x, y = w * (step % track["cols"]), h * (step // track["cols"])
            np.testing.assert_array_equal(picture.crop((x, y, x + w, y + h)), image)


def test_native_replays_and_benchmarks(tmp_path):
    # Generate a fresh, small dashboard without changing the shared publication.
    (tmp_path / "modal").symlink_to(ROOT / "modal")
    src = tmp_path / "official"
    results = src / "results"
    results.mkdir(parents=True)
    (src / "families").symlink_to(SRC / "families")
    hopper = "transfer-hopper-001"
    if (CONTACTS / (hopper + ".json")).is_file():
        (results / hopper).symlink_to(SRC / "results" / hopper)
    for item in (JOB, "bench-brax-halfcheetah-002", "bench-swingup-001"):
        (results / item).symlink_to(SRC / "results" / item)
    data = build(tmp_path)
    payload = data["transfer"][0]["playback"]
    assert payload["family"] and payload["disagreements"] == [1]
    assert payload["active"] == [0] and payload["total"] == 22
    assert payload["peak"] == 1220
    assert [x["update"] for x in payload["samples"]] == [0, 1220, 24414]
    camera = Camera(load("l/h4_cartpole"), downscale=2)
    for sample, steps in zip(payload["samples"], [(59, 59), (75, 68), (24, 26)], strict=True):
        original, engine = sample["lanes"]
        assert (original["n"], engine["n"]) == steps
        name = f'{sample["update"]:06d}.npz'
        check_frame(original, camera, CONTACTS / JOB / name)
        check_frame(engine, camera, ROOT / "modal" / JOB / "feedback" / name)
    page = tmp_path / "index.html"
    page.write_text(render(data))
    subprocess.run([".venv-player/bin/python", "-c", """
import sys
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    chrome = p.chromium.launch()
    errors = []
    for width in (1280, 360):
        page = chrome.new_page(viewport={"width": width, "height": 850}, offline=True)
        page.set_default_timeout(4500)
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(sys.argv[1])
        for title, suite in (("HalfCheetah", "Brax"), ("Cartpole · dense", "dm_control")):
            page.locator("#cards button").filter(has_text=title).first.click()
            assert "Original " + suite in page.inner_text("#episodes summary")
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            assert page.evaluate("[...document.querySelectorAll('.card')].every(e=>e.scrollWidth<=e.clientWidth+1)")
        page.wait_for_selector("#play:enabled")
        assert "Nominal peak" in page.inner_text("#checkpoint option:checked")
        assert not page.is_visible("#simulation")
        assert "NablaEngine GPU" in page.inner_text("#port strong")
        assert "1.3407" in page.inner_text("#compareSummary")
        assert "goal · 75" in page.inner_text("#native")
        assert "goal · 68" in page.inner_text("#port")
        page.locator("#seek").press("Home")
        assert "0 / 75" in page.inner_text("#progress")
        page.select_option("#checkpoint", index=2)
        page.wait_for_selector("#play:enabled")
        assert "hazard · 24" in page.inner_text("#native")
        assert "hazard · 26" in page.inner_text("#port")
        assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
        if page.locator("#choose option").count() == 2:
            page.select_option("#choose", index=1)
            page.wait_for_selector("#play:enabled")
            assert "3,660" in page.inner_text("#checkpoint option:checked")
            page.select_option("#checkpoint", index=2)
            page.wait_for_selector("#play:enabled")
            assert "timeout · 256" in page.inner_text("#native")
            assert "hazard · 88" in page.inner_text("#port")
            assert "4 of 22" in page.inner_text("#compareNote")
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
        page.close()
    chrome.close()
    assert not errors, errors
""", page.as_uri()], check=True, timeout=35)
