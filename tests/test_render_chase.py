"""Paired visual-state evidence and present-day public Chase rendering."""

import json
import subprocess
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from playgrad import threed
from playgrad.files import read
from playgrad.pixels import Renderer
from reference.player_inputs import cmd, relative
from scripts.render_chase import (
    ACTIONS,
    GAME,
    IMPACTS,
    SEEDS,
    TASK,
    check,
    difference,
    replay,
    verify_contacts,
)
from scripts.render_duel import summary

REPORT = Path("reports/player-chase")


def test_original_motion_and_reflections():
    data = read(REPORT / "probes.json")
    states = replay()
    assert data["actions"] == list(ACTIONS)
    assert data["seeds"] == list(SEEDS)
    assert set(states) == set(data["records"]) == set(data["rgb"])
    assert len(states) == 90
    assert all(check(data["records"][k], s) for k, s in states.items())
    assert (
        sum(
            difference(row["player_angle"], row["player"]["yaw"]) > 1e-7
            for row in data["records"].values()
        )
        == 42
    )
    contacts = read(REPORT / "contacts.json")
    verify_contacts(contacts)
    assert len(contacts["rows"]) == 3 * len(IMPACTS)
    for i, row in enumerate(contacts["rows"]):
        difference_at_contact = difference(
            row["target"]["heading"], row["target_angle"]
        )
        assert (difference_at_contact > 1e-7) == (i % 3 == 1)
    for role in ("chase_player", "chase_target"):
        assert contacts["clips"][role]["run"] == pytest.approx(20 / 30)


def test_original_camera_centers():
    # Instrument the local renderer immediately after collision clipping.
    # Use the recorded Three.js world-space camera positions independently
    # of the segmented silhouettes or the native image size.
    observations = read(REPORT / "probes.json")["records"]
    probe = """
import json, sys
from pathlib import Path
from playwright.sync_api import sync_playwright

source = Path("playgrad/threed/renderer.js").read_text()
anchor = "  const amber="
assert source.count(anchor) == 1
source = source.replace(anchor, "  return {camera:[ox,oy,oz],avatar,fov};" + anchor)
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--disable-gpu", "--disable-background-networking"])
    page = browser.new_page(offline=True, service_workers="block")
    page.add_script_tag(content=source)
    rows = page.evaluate('''states => {
      const canvas=document.createElement("canvas"), rows={};
      canvas.width=960; canvas.height=540;
      for(const [key,s] of Object.entries(states)) rows[key]=render3D(canvas,s,s.game);
      return rows;
    }''', json.load(sys.stdin))
    print(json.dumps(rows))
    browser.close()
"""
    result = subprocess.run(
        [".venv-player/bin/python", "-c", probe],
        input=json.dumps(replay()),
        capture_output=True,
        check=True,
        text=True,
        timeout=60,
    )
    poses = json.loads(result.stdout)
    assert set(poses) == set(observations)
    for key, row in poses.items():
        assert row["avatar"] == observations[key]["avatar"]
        assert row["fov"] == 68
        np.testing.assert_allclose(
            row["camera"], observations[key]["camera"], atol=1e-7, rtol=0
        )


def test_visual_stride_restore_and_old_snapshot():
    initial = threed.reset(GAME, 42)
    turned = threed.step(GAME, initial, cmd(ms=17, mouse=relative(100, 0)))
    assert turned["player_heading"] == initial["yaw"] != turned["yaw"]
    assert not turned["player_moving"] and not turned["player_stride_ms"]
    step = cmd(ms=100, key_hold=["d"])
    moved = threed.step(GAME, turned, step)
    assert moved["player_moving"] and moved["player_stride_ms"] == pytest.approx(150.0)
    assert moved == threed.step(GAME, json.loads(json.dumps(turned)), step)
    fields = (
        "player_heading",
        "target_visual_heading",
        "player_moving",
        "target_moving",
        "player_stride_ms",
        "target_stride_ms",
    )
    old = {k: v for k, v in turned.items() if k not in fields}
    resumed = threed.step(GAME, old, step)
    assert {k: v for k, v in resumed.items() if k not in fields} == {
        k: v for k, v in moved.items() if k not in fields
    }


def test_rgb_visibility_and_heading():
    data = read(REPORT / "probes.json")
    for name, group in data["masks"].items():
        assert group["all"] == summary(group["rows"])
        if name.endswith("_viewer"):
            assert not group["all"]["disagreements"]
            assert group["all"]["p95"] < 0.01
            assert group["pooled_iou"] > 0.60
            assert (
                group["pooled_iou"]
                > data["masks"][name.replace("_viewer", "_before")]["pooled_iou"]
            )
    states = replay()
    with Renderer() as renderer:
        frames = dict(
            zip(states, renderer.frames(TASK, list(states.values())), strict=True)
        )
        for k, image in frames.items():
            assert data["rgb"][k]["low_viewer"] == sha256(image.tobytes()).hexdigest()
        side = states["42-4"]
        previous = renderer.frame(TASK, {**side, "player_heading": side["yaw"]})
        assert not np.array_equal(previous, frames["42-4"])
        hidden = renderer.frame(
            TASK,
            {
                **side,
                "score": 1e6,
                "reward": 12,
                "visible": not side["visible"],
                "rng": 9,
            },
        )
        np.testing.assert_array_equal(hidden, frames["42-4"])
