"""Self-contained score publication, including partial input and offline controls."""

import json
import subprocess
import sys
from pathlib import Path


def test_partial_runs_and_unaudited_original(tmp_path):
    from playgrad.files import read, write
    from scripts.official_dashboard import build, render

    results = tmp_path / "official/results"
    d = results / "bench-example"
    write(
        d / "verified.json",
        read("reports/official/results/bench-swingup-001/verified.json"),
    )
    write(
        d / "original.json",
        {"task": "cartpole-swingup", "private": "secret detail", "mean_return": 999},
    )
    write(
        results / "transfer-missing/native-curve.json",
        {"level": "s/h4_thrust_aim", "rows": [None, {"score": 0}]},
    )
    partial = results / "transfer-partial/native-curve.json"
    partial.parent.mkdir(parents=True)
    partial.write_text('{"rows":')
    out = build(tmp_path)
    b = out["dmc"][0]
    assert (
        not out["transfer"] and b["native"] is None and b["warnings"] and not b["curve"]
    )
    assert "secret detail" not in render(out)
    write(
        partial,
        {
            "level": "s/h4_thrust_aim",
            "rows": [
                {
                    "update": 1,
                    "steps": 25,
                    "event": "goal",
                    "solved": True,
                    "score": 1.14,
                }
            ],
        },
    )
    write(
        tmp_path / "modal/transfer-partial/bench/eval_bench_nominal.json",
        {
            "results": {
                "1": {"actor": "ema", "update": 1, "return": 1.15, "episodes": 128}
            }
        },
    )
    found = build(tmp_path)["transfer"][0]
    assert found["original"][0]["v"] == 1.14 and found["curve"][0]["v"] == 1.15


def matched_fixture(tmp_path):
    """Exercise the control before publication using stock traces only in tmp_path."""
    import pytest

    from playgrad.files import read, write
    from scripts.official_dashboard import build

    src = Path("reports/official")
    stock, job = "transfer-h4-001", "transfer-h4-matched-001"
    fixture = tmp_path / "official"
    for file in ("verified.json", "native-curve.json"):
        write(fixture / "results" / job / file, read(src / "results" / stock / file))
    plan = tmp_path / "modal" / job / "reservation.json"
    write(plan, {"plan": {"jobs": [{"gpu": "L4"}]}})
    with pytest.raises(ValueError, match="training conditions differ"):
        build(tmp_path)
    write(plan, {"plan": {"jobs": [{"gpu": "L40S"}]}})
    traces = src / "drift" / stock
    target = fixture / "drift" / job
    write(target / "drift.json", {**read(traces / "drift.json"), "job": job})
    for file in traces.glob("*.npz"):
        (target / file.name).symlink_to(file.resolve())
    return build(tmp_path)["transfer"][0]


def test_verified_scores_and_static_page(tmp_path):
    from playgrad.viewer import PUBLICATIONS
    from scripts.official_dashboard import build, render

    assert PUBLICATIONS["/official.html"] == Path("reports/official.html")
    assert "/official/results" not in PUBLICATIONS
    payload = build()
    for run in payload["dmc"]:
        if run.get("id") not in {
            "bench-cheetah-001",
            "bench-swingup-001",
            "bench-sparse-001",
        }:
            continue
        assert len(run["curve"]) == 21 and run["curve"][-1]["u"] == 24414
        assert len(run["trials"]) == 10 and run["native"] > 0
        assert run["nominal"] == run["curve"][-1]["v"]
    assert (
        len(payload["frozen"]) == 2
        and payload["frozen"][0]["results"]["all"]["original_wins"] == 311
    )
    assert any(row["smoke"] for row in payload["transfer"])
    h4 = [
        r
        for r in payload["transfer"]
        if r["name"] == "s/h4_thrust_aim" and not r["smoke"]
    ]
    control = matched_fixture(tmp_path)
    if not any(r["id"] == control["id"] for r in h4):
        payload["transfer"].insert(1, control)
        h4.insert(1, control)
    assert [r["training"] for r in h4] == [
        "L4 · baseline training",
        "L40S · stock control",
        "L40S · corrected training",
    ]
    assert all(r["playback"]["total"] == 22 for r in h4)
    assert not h4[1]["disk"] and h4[1]["playback"]["gpu_diff"] == []
    assert all("gpu" not in s for s in h4[1]["playback"]["samples"])
    assert len(payload["procedural"]) == 6
    assert sum(r["attempts"] for r in payload["procedural"]) == 15360
    for task in ("s/h4_thrust_aim", "m/arm_left", "s/h2_one_wheel_car"):
        playback = next(
            r["playback"]
            for r in payload["transfer"]
            if r["name"] == task and not r["smoke"]
        )
        assert playback["total"] == 22
        assert (
            playback["samples"][0]["update"] == 0
            and playback["samples"][-1]["update"] == 24414
        )
        assert all(
            len(t["score"]) == t["n"] + 1 and len(t["a"]) == t["n"]
            for r in playback["samples"]
            for t in r["lanes"]
        )
        if task == "s/h4_thrust_aim":
            assert [s["update"] for s in playback["samples"]] == [
                0,
                1220,
                4880,
                10980,
                24414,
            ]
            compare_pixels(playback["samples"][2]["lanes"])
            assert playback["gpu_diff"] == [5, 0]
            assert [x["end"] for x in playback["samples"][2]["gpu"]] == [
                "goal",
                "hazard",
            ]
    html = render(payload)
    assert "receipt.json" not in html and "/work/" not in html and "ckpt/" not in html
    assert "https://github.com/sailab-ai" in html
    path = tmp_path / "snapshot.html"
    path.write_text(html)
    subprocess.run(
        [".venv-player/bin/python", __file__, str(path)], check=True, timeout=35
    )


def test_published_h4_runs_use_independent_original_traces(tmp_path):
    import numpy as np
    import pytest

    from playgrad.files import read, sha, write
    from scripts.official_dashboard import disk_training

    # Check the actual static publication as well as the fresh build tested above.
    html = Path("reports/official.html").read_text()
    payload = json.loads(
        html.split('<script type="application/json" id="data">')[1].split("</script>")[
            0
        ]
    )
    runs = {r["id"]: r for r in payload["transfer"]}
    root = Path("reports/official")
    expected = [
        ("transfer-h4-001", "L4", 7, "hazard"),
        ("transfer-h4-disk-001", "L40S", 21, "goal"),
    ]
    matched = "transfer-h4-matched-001"
    if matched in runs:
        expected.append((matched, "L40S", None, None))
        assert runs[matched]["training"] == "L40S · stock control"
        assert runs[matched]["playback"]["gpu_diff"] == []
    for job, hardware, goals, last in expected:
        run = runs[job]
        folder = root / "results" / job
        config = read(folder / "verified.json")
        assert config["seed"] == 0 and config["unique_starts"] == 1
        assert (
            read(root.parent / "modal" / job / "reservation.json")["plan"]["jobs"][0][
                "gpu"
            ]
            == hardware
        )
        assert run["disk"] == (job == "transfer-h4-disk-001")
        if goals is not None:
            assert sum(r["event"] == "goal" for r in run["original"]) == goals
            assert run["original"][-1]["event"] == last
        assert len(run["original"]) == run["playback"]["total"] == 22
        drift = root / "drift" / job
        records = read(drift / "drift.json")["checks"]
        originals = read(folder / "native-curve.json")["rows"]
        for score, record, original in zip(
            run["original"], records, originals, strict=True
        ):
            assert score["u"] == record["update"] == original["update"]
            assert (
                score["v"] == original["score"] and score["event"] == original["event"]
            )
            assert (
                record["fresh_reference_exact"] and record["actor"] == original["actor"]
            )
            name = f"{score['u']:06d}"
            raw, trace = folder / name / "native.npz", drift / f"{name}.npz"
            assert sha(raw) == original["trajectory"] == record["original_sha256"]
            assert sha(trace) == record["trace_sha256"]
            with (
                np.load(raw, allow_pickle=False) as source,
                np.load(trace, allow_pickle=False) as replay,
            ):
                for k in ("actions", "rewards", "observations"):
                    np.testing.assert_array_equal(source[k], replay["original_" + k])
    base = runs["transfer-h4-001"]["playback"]
    disk = runs["transfer-h4-disk-001"]["playback"]
    assert base["gpu_diff"] == [5, 0] and disk["gpu_diff"] == []
    assert (
        base["samples"][-1]["lanes"][0]["png"] != disk["samples"][-1]["lanes"][0]["png"]
    )
    assert [s["update"] for s in disk["samples"]] == [0, 1220, 23180, 24414]
    for sample in disk["samples"]:
        assert "gpu" not in sample
        compare_pixels(sample["lanes"], "transfer-h4-disk-001", sample["update"])
    # A stale training label must never make a baseline replay appear corrected.
    example = tmp_path / "results" / "test-run"
    write(example / "verified.json", config)
    write(example / "comparison.json", read(folder / "comparison.json"))
    write(tmp_path / "drift/test-run/drift.json", {"contact_xml": "0" * 64})
    with pytest.raises(ValueError, match="contact models"):
        disk_training(tmp_path, example)


def compare_pixels(lanes, job="transfer-h4-001", update=4880):
    import base64
    import io

    import numpy as np
    from PIL import Image

    from playgrad.kinetix_pixels import Camera
    from playgrad.physics import load
    from scripts.official_playback import LANES

    camera = Camera(load("s/h4_thrust_aim"), downscale=2)
    with np.load(
        f"reports/official/drift/{job}/{update:06d}.npz", allow_pickle=False
    ) as tape:
        for lane, key in zip(lanes, LANES, strict=True):
            image = Image.open(io.BytesIO(base64.b64decode(lane["png"])))
            for i in (0, 14, lane["n"]):
                ref = camera.rgb(
                    {"q": tape[key + "_q"][i], "v": tape[key + "_v"][i], "step": i}
                )
                x, y = 250 * (i % lane["cols"]), 250 * (i // lane["cols"])
                np.testing.assert_array_equal(
                    np.asarray(image.crop((x, y, x + 250, y + 250))), ref
                )


def browser(path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        chromium = p.chromium.launch()
        errors = []
        for width in (1280, 360):
            page = chromium.new_page(
                viewport={"width": width, "height": 850}, offline=True
            )
            page.set_default_timeout(3000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(path.as_uri())
            page.get_by_role(
                "button", name="Cartpole · sparse", exact=False
            ).first.click()
            assert "sparse" in page.inner_text("#title")
            assert "675 ± 139" in page.inner_text("#targets")
            assert "24,414" in page.inner_text("#benchChart output")
            page.locator("#benchChart input").press("Home")
            assert "1,220" in page.inner_text("#benchChart output")
            page.locator("#benchChart button").last.click()
            assert "2,440" in page.inner_text("#benchChart output")
            page.locator("#benchChart summary").click()
            assert page.locator("#benchChart tbody tr").count() == 21
            page.locator("#episodes summary").click()
            assert page.locator(".roll b").count() == 10
            page.wait_for_selector("#play:enabled")
            assert page.locator("#randomRows tr").count() == 6
            assert "hazard · 25" in page.inner_text("#native")
            assert "goal · 26" in page.inner_text("#port")
            page.locator("#seek").press("Home")
            assert "0 / 26" == page.inner_text("#progress")
            page.click("#next")
            assert "1 / 26" == page.inner_text("#progress")
            page.click("#play")
            page.wait_for_function("Number(document.querySelector('#seek').value)>1")
            page.click("#play")
            page.select_option("#simulation", value="2")
            page.wait_for_selector("#play:enabled")
            assert "hazard · 25" in page.inner_text("#port")
            for index, event in (("3", "goal"), ("4", "hazard")):
                page.select_option("#simulation", value=index)
                page.wait_for_selector("#play:enabled")
                assert event in page.inner_text("#port")
            assert "L40S" in page.inner_text(
                "#h4Scope"
            ) and "seed 0" in page.inner_text("#h4Scope")
            assert "L40S stock control" in page.inner_text("#h4Scope")
            page.get_by_role(
                "button", name="s/h4_thrust_aim · L40S · corrected training", exact=True
            ).click()
            page.wait_for_selector("#play:enabled")
            assert "transfer-h4-disk-001" in page.inner_text("#choose option:checked")
            assert "corrected training" in page.inner_text("#replayTitle")
            assert "21 of 22" in page.inner_text("#outcomes")
            assert "24,414" in page.inner_text("#checkpoint option:checked")
            assert page.locator("#simulation option").count() == 2
            assert "corrected disk" in page.inner_text("#port")
            assert "goal · 26" in page.inner_text("#native")
            assert "1.3474" in page.inner_text("#native")
            assert "GPU" not in page.inner_text("#actorNote")
            final_image = page.locator("#native canvas").evaluate(
                "canvas=>canvas.toDataURL()"
            )
            page.click("#play")
            page.wait_for_function("Number(document.querySelector('#seek').value)>0")
            page.click("#play")
            assert (
                page.locator("#native canvas").evaluate("canvas=>canvas.toDataURL()")
                != final_image
            )
            page.select_option("#checkpoint", index=0)
            page.wait_for_selector("#play:enabled")
            assert "hazard · 25" in page.inner_text("#native")
            page.get_by_role(
                "button", name="s/h4_thrust_aim · L40S · stock control", exact=True
            ).click()
            page.wait_for_selector("#play:enabled")
            assert "transfer-h4-matched-001" in page.inner_text(
                "#choose option:checked"
            )
            assert "L40S · stock control" in page.inner_text("#replayTitle")
            assert "stock contacts" in page.inner_text("#actorNote")
            assert "24,414" in page.inner_text("#checkpoint option:checked")
            assert page.locator("#simulation option").all_text_contents() == [
                "MuJoCo CPU",
                "Planar CPU",
            ]
            page.locator("#seek").press("Home")
            page.click("#next")
            assert page.inner_text("#progress").startswith("1 / ")
            page.locator("#compareRuns").get_by_role(
                "button", name="s/h4_thrust_aim · L4 · baseline training", exact=True
            ).click()
            page.wait_for_selector("#play:enabled")
            assert "baseline training" in page.inner_text("#replayTitle")
            assert page.locator("#simulation option").count() == 4
            for name in ("m/arm_left", "s/h2_one_wheel_car"):
                page.get_by_role("button", name=name+" · L40S", exact=True).first.click()
                page.wait_for_selector("#play:enabled")
                assert page.inner_text("#transferTitle") == name
                page.select_option("#checkpoint", index=0)
                page.wait_for_selector("#play:enabled")
                assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            page.select_option(
                "#choose", index=page.locator("#choose option").count() - 1
            )
            assert "hazard" in page.inner_text("#outcomes")
            page.click("#sizes button[value=s]")
            assert "10 levels" in page.inner_text("#frozenCards")
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            page.close()
        chromium.close()
        assert not errors, errors


if __name__ == "__main__":
    browser(Path(sys.argv[1]))
