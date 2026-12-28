"""Offline paired PPO controls, protocol checks and per-device transfer labels."""

import subprocess
import sys
from pathlib import Path

ROOT = Path("reports").resolve()
JOB = "kinetix-ppo-prefix-001"


def original_fixture(root, native, stop, *, index=1, engine=False, gpu="L4"):
    """Local layout only. Different wins make swapping the two score sources observable."""
    from playgrad.files import read, sha, write
    from scripts.official_dashboard import PPO_TASKS, original_prefix, ppo_task

    level = PPO_TASKS[index - 1][1]
    kind = "kinetix-ppo-prefix" if engine else "kinetix-jax2d-prefix"
    job = f"{kind}-{index:03}"
    src = ROOT / "modal" / JOB
    raw = root / "modal" / job
    raw.mkdir(parents=True)
    if index == 1:
        (raw.parent / JOB).symlink_to(src)
    (raw / "effective.json").symlink_to(src / "effective.json")
    data = read(src / "update.json")
    data.update(
        level=level,
        source="nablaengine" if engine else "original",
        jax="0.12.0.1" if engine else "0.9.0",
        completed_updates=stop,
        budget_exhausted=stop < 762,
    )
    data["history"] = data["history"][:stop]
    data["checkpoints"] = [p for p in data["checkpoints"] if p["update"] <= stop]
    write(raw / "update.json", data)
    for actor in data["checkpoints"]:
        name = f"model-{actor['update']}.msgpack"
        (raw / name).symlink_to(src / name)
    meta = read(src / "evaluation.json")
    meta.update(
        check=kind,
        task=level,
        platform="NVIDIA " + gpu,
        backend="nabla_cuda" if engine else "jax2d",
        updates=stop,
        decisions=stop * 131072,
        optimizer_steps=stop * 256,
        update_sha256=sha(raw / "update.json"),
    )
    write(raw / "evaluation.json", meta)
    receipt = read(src / "receipt.json")
    receipt["gpu"] = gpu
    receipt["hashes"] = {f.name: sha(f) for f in raw.iterdir()}
    write(raw / "receipt.json", receipt)
    if not engine:
        assert original_prefix(root, native, index) is None
    scored = read(ROOT / "official/results" / JOB / "original.json")
    scored.update(
        level=level, source=data["source"], update_sha256=sha(raw / "update.json")
    )
    scored["checkpoints"] = scored["checkpoints"][: len(data["checkpoints"])]
    scored["checkpoints"][-1].update(
        wins=9, episode_solve_rates=0.45, episode_returns=0.7
    )
    write(root / "official/results" / job / "original.json", scored)
    return original_prefix(root, native) if index == 1 else ppo_task(root, index)


def test_full_original_and_hardware_mismatch(tmp_path):
    import pytest

    from playgrad.files import read, write
    from scripts.official_dashboard import cartpole_ppo, original_prefix

    native = cartpole_ppo(ROOT)
    control = original_fixture(tmp_path, native, 762)
    assert not control["partial"] and len(control["common"]) == 14
    receipt = tmp_path / "modal/kinetix-jax2d-prefix-001/receipt.json"
    write(receipt, {**read(receipt), "gpu": "L40S"})
    with pytest.raises(ValueError, match="PPO hardware"):
        original_prefix(tmp_path, native)


def test_ppo_stops_and_unavailable_runs(tmp_path):
    import pytest

    from playgrad.files import read, write
    from scripts.official_dashboard import ppo_task

    assert ppo_task(tmp_path, 3) is None
    with pytest.raises(ValueError, match="Inconsistent PPO timing"):
        original_fixture(tmp_path, None, 17, index=3, engine=True)
    folder = tmp_path / "modal/kinetix-ppo-prefix-003"
    write(
        folder / "receipt.json", {**read(folder / "receipt.json"), "status": "failed"}
    )
    assert ppo_task(tmp_path, 3) is None


def test_simulator_scores_can_arrive_first(tmp_path):
    from scripts.official_dashboard import ppo_task

    (tmp_path / "modal").symlink_to(ROOT / "modal")
    panel = Path("official/results") / JOB / "simulator.json"
    (tmp_path / panel).parent.mkdir(parents=True)
    (tmp_path / panel).symlink_to(ROOT / panel)
    task = ppo_task(tmp_path, 1)
    assert task["control"] is None and len(task["rows"]) == 14
    assert all(row["original"] is None and row["engine"] for row in task["rows"])


def test_ppo_staging_and_integrity(tmp_path):
    import pytest

    from playgrad.files import read, write
    from scripts.official_dashboard import cartpole_ppo

    assert cartpole_ppo(tmp_path) is None
    (tmp_path / "modal").symlink_to(ROOT / "modal")
    results = tmp_path / "official/results" / JOB
    src = ROOT / "official/results" / JOB
    original = read(src / "original.json")
    write(results / "original.json", original)
    assert cartpole_ppo(tmp_path) is None
    write(results / "simulator.json", {"checkpoints": []})
    with pytest.raises(ValueError, match="Mismatched frozen"):
        cartpole_ppo(tmp_path)
    (results / "simulator.json").write_bytes((src / "simulator.json").read_bytes())
    original["checkpoints"][3]["sha256"] = "0" * 64
    write(results / "original.json", original)
    with pytest.raises(ValueError, match="Unmatched Cartpole"):
        cartpole_ppo(tmp_path)


def test_paired_cartpole_controls(tmp_path):
    import pytest

    from playgrad.files import write
    from scripts.official_dashboard import build, cartpole_ppo, render

    # Two rows with the same scene, including a synthetic H100 layout fixture.
    # No fixture scores are published.
    for index, (gpu, n, status) in enumerate(
        [("L40S", 20740, "timed_out"), ("H100", 24414, "completed")]
    ):
        run = f"transfer-walker-test-{index}"
        raw = tmp_path / "modal" / run
        write(
            raw / "reservation.json",
            {"plan": {"jobs": [{"gpu": gpu, "task": "l/mjc_walker"}]}},
        )
        write(raw / "receipt.json", {"gpu": gpu, "status": status})
        write(
            tmp_path / "official/results" / run / "native-curve.json",
            {
                "level": "l/mjc_walker",
                "rows": [
                    {
                        "update": n,
                        "steps": 64,
                        "event": "goal",
                        "solved": True,
                        "score": 1.03,
                    }
                ],
            },
        )
    # Level placeholders stay in this test directory and are never published.
    original_fixture(tmp_path, None, 1, index=2)
    original_fixture(tmp_path, None, 64, index=3, engine=True, gpu="H100")
    original_fixture(tmp_path, None, 64, index=4, engine=True)
    original_fixture(tmp_path, None, 128, index=4)
    data = build(tmp_path)
    hopper, walker, cheetah = data["ppoTasks"]
    assert hopper["backend"] == "original" and len(hopper["rows"]) == 2
    assert walker["backend"] == "nablaengine" and walker["control"] is None
    assert [r["u"] for r in cheetah["control"]["common"]] == [0, 1, 64]
    assert [r["device"] for r in data["transfer"]] == ["L40S · partial", "H100"]
    data["cartpole"] = p = cartpole_ppo(ROOT)
    p["control"] = original_fixture(tmp_path / "limited", p, 128)
    assert p["control"]["partial"] and len(p["control"]["common"]) == 4
    assert len(p["rows"]) == 14 and len(p["first"]) == 3
    assert p["rows"][7]["u"] == 384 and p["rows"][7]["original"]["wins"] == 20
    assert p["rows"][7]["engine"]["wins"] == 6
    assert p["rows"][-1]["decisions"] == 99876864
    assert p["rows"][-1]["seconds"] == pytest.approx(210.058741591)
    assert p["sync"] == pytest.approx(199.019325567)
    assert p["call"] == pytest.approx(290.768804658)
    page = tmp_path / "result.html"
    page.write_text(render(data))
    subprocess.run(
        [".venv-player/bin/python", __file__, str(page)], check=True, timeout=40
    )


def browser(path):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        chrome = p.chromium.launch()
        errors = []
        for width in (1280, 360):
            page = chrome.new_page(
                viewport={"width": width, "height": 860}, offline=True
            )
            page.set_default_timeout(3200)
            page.on("pageerror", lambda err: errors.append(str(err)))
            page.goto(path.as_uri())
            assert page.is_visible("#ppoLink")
            assert "Time limit · 128 / 762" in page.inner_text("#ppoBudget")
            assert "16,777,216" in page.inner_text("#ppoControlUpdate")
            assert "Jax2D training 9" in page.inner_text("#ppoControlChart output")
            assert "NablaEngine training 20" in page.inner_text(
                "#ppoControlChart output"
            )
            assert page.locator("#ppoControlChart circle").count() == 8
            page.click('#ppoControlMetrics [data-key="return"]')
            assert "0.70000" in page.inner_text("#ppoControlChart output")
            page.locator("#ppoControlChart input").press("ArrowLeft")
            assert "8,388,608" in page.inner_text("#ppoControlUpdate")
            assert "20" in page.inner_text(
                "#ppoControlRows tr:last-child td:first-of-type"
            )
            assert "19.01 s" in page.inner_text("#ppoControlSeconds")
            assert "L40S · partial" in page.inner_text("#transferKind")
            assert "Partial run" in page.inner_text("#outcomes")
            page.locator("#compareRuns").get_by_role(
                "button", name="l/mjc_walker · H100"
            ).click()
            assert page.inner_text("#transferKind") == "H100"
            assert "Partial run" not in page.inner_text("#outcomes")
            assert "24,414" in page.inner_text("#outcomes")
            page.click("#ppoLink")
            assert "762" in page.inner_text("#ppoUpdate")
            assert "99,876,864" in page.inner_text("#ppoActor")
            assert page.locator("#ppoChart polyline").count() == 2
            assert page.locator("#ppoChart circle").count() == 28
            for value in ("33.59", "199.02", "210.06", "290.77"):
                assert value in page.inner_text("#ppoTime")
            page.locator("#ppoJump button").filter(has_text="Largest gap").click()
            assert "384" in page.inner_text("#ppoUpdate")
            assert "Jax2D 20" in page.inner_text("#ppoChart output")
            assert "NablaEngine 6" in page.inner_text("#ppoChart output")
            page.click('#ppoMetrics [data-key="return"]')
            assert "0.33426" in page.inner_text("#ppoChart output")
            assert "1.32814" in page.inner_text("#ppoChart output")
            page.locator("#ppoJump button").filter(has_text="Best Jax2D").click()
            assert "448" in page.inner_text("#ppoUpdate")
            page.locator("#ppoJump button").filter(has_text="Best engine").click()
            assert "640" in page.inner_text("#ppoUpdate")
            page.click('#ppoMetrics [data-key="length"]')
            page.locator("#ppoChart input").press("Home")
            assert "34.3" in page.inner_text("#ppoChart output")
            page.locator("#ppoChart input").press("ArrowRight")
            assert "131,072" in page.inner_text("#ppoActor")
            page.click("#ppoChart summary")
            assert page.locator("#ppoChart tbody tr").count() == 14
            page.click("#ppoFirst summary")
            assert page.locator("#ppoFirstRows tr").count() == 3
            assert "783.296" in page.inner_text("#ppoFirstRows")
            assert "fdd512e3" in page.inner_text("#ppoFirstNote")
            assert page.locator("#ppoProtocol .scroll").evaluate(
                "e => e.scrollWidth<=e.clientWidth"
            )
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            assert page.evaluate(
                "document.getElementById('ppoPair').parentNode.scrollWidth<=document.getElementById('ppoPair').parentNode.clientWidth"
            )
            page.click("#ppoChart summary")
            page.click('#ppoMetrics [data-key="wins"]')
            page.locator("#ppoJump button").filter(has_text="Largest gap").click()
            page.locator("#ppo").screenshot(path=str(path.parent / f"ppo-{width}.png"))
            page.select_option("#ppoScene", label="Hopper")
            assert page.is_disabled("#ppoTraining")
            assert "Jax2D · L4 · JAX 0.9.0" in page.inner_text("#ppoHardware")
            assert "Time limit" in page.inner_text("#ppoIntro")
            assert "l/mjc_hopper" in page.inner_text("#ppoEvalNote")
            assert not page.is_visible("#ppoControl")
            assert not page.is_visible("#ppoFirst")
            assert page.locator("#ppoChart circle").count() == 2
            assert page.locator("#ppoJump button").count() == 2
            page.select_option("#ppoScene", label="Walker")
            assert "NablaEngine 1.0.5 · H100" in page.inner_text("#ppoHardware")
            assert "Only Jax2D" in page.inner_text("#ppoIntro")
            assert "update 64" in page.inner_text("#ppoIntro")
            assert page.locator("#ppoPair tr").count() == 1
            page.select_option("#ppoScene", label="HalfCheetah")
            assert page.is_enabled("#ppoTraining")
            assert "Time limit · 64 / 762" in page.inner_text("#ppoBudget")
            assert "8,388,608" in page.inner_text("#ppoControlUpdate")
            page.select_option("#ppoTraining", index=1)
            assert "Update 128" in page.inner_text("#ppoUpdate")
            assert page.locator("#ppoControlChart circle").count() == 6
            assert page.evaluate("document.body.scrollWidth<=window.innerWidth")
            page.select_option("#ppoScene", label="Cartpole")
            assert page.locator("#ppoJump button").count() == 4
            assert page.locator("#ppoFirstRows tr").count() == 3
            assert page.is_visible("#ppoControl")
            page.close()
        chrome.close()
        assert not errors, errors


if __name__ == "__main__":
    browser(Path(sys.argv[1]))
