"""Pinned final specialist decisions and local playback versus original Kinetix inputs."""

import json
import subprocess
import sys
import threading
import warnings
from pathlib import Path


def panel(*, full=False):
    import numpy as np

    from playgrad import agent, runtime, viewer
    from playgrad.viewer_transfer import LABELS, catalog, observation, recording

    choices = catalog()
    assert set(choices) == set(runtime.LEVELS) | {runtime.THRUST}
    assert sum(map(len, choices.values())) == 104
    rows = []
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("once")
        for task, options in sorted(choices.items()):
            if full:
                print(task, len(rows), flush=True)
            assert {
                k for k in viewer.policies(task) if k.startswith("transfer-")
            } == set(options)
            root = runtime.reset(task)
            obs = observation(task, root)
            for job, meta in options.items():
                level = task.removeprefix("kinetix/")
                source = recording(task, job)
                path = meta["root"] / "episodes" / job / level / "final/native.npz"
                with np.load(path, allow_pickle=False) as z:
                    original = z["observations"][0]
                assert source["width"] == len(obs) == len(original)
                command = agent.action(task, root, job)
                assert np.isfinite(command).all()
                maximum = float(np.max(np.abs(obs - original)))
                action_error = float(
                    np.max(np.abs(np.subtract(command, source["commands"][0])))
                )
                row = {
                    "task": task,
                    "job": job,
                    "training": level == meta["training"],
                    "actor_sha256": meta["weights"],
                    "observation_error": maximum,
                    "opening_command_error": action_error,
                    "original": source["final"],
                }
                rows.append(row)
                if full:
                    for backend in ("mujoco_cpu", runtime.PLANAR):
                        start = runtime.reset(task, backend=backend)
                        np.testing.assert_array_equal(observation(task, start), obs)
                        row[backend] = {
                            "feedback": episode(
                                task, job, start, source["commands"], True
                            ),
                            "fixed": episode(
                                task, job, start, source["commands"], False
                            ),
                        }
    assert {r["job"] for r in rows} == set(LABELS)
    return {
        "rows": rows,
        "warnings": sorted({str(w.message) for w in seen}),
        "max_observation_error": max(r["observation_error"] for r in rows),
        "max_opening_command_error": max(r["opening_command_error"] for r in rows),
    }


def episode(task, job, state, commands, feedback):
    from playgrad import agent, runtime

    first = None
    gap = 0.0
    for t in range(256 if feedback else len(commands)):
        a = agent.action(task, state, job) if feedback else commands[t]
        if t < len(commands):
            delta = max(abs(x - y) for x, y in zip(a, commands[t], strict=True))
            gap = max(gap, delta)
            if first is None and delta > 1e-5:
                first = t + 1
        state = runtime.step(task, state, a)
        if state["terminated"] or state["truncated"]:
            break
    event = {1: "goal", -1: "hazard"}.get(
        state["event"], "timeout" if state["truncated"] else "inputs ended"
    )
    return {
        "steps": state["step"],
        "score": state["score"],
        "event": event,
        "max_delta": gap,
        "first_over_1e-5": first,
    }


def test_all_104_resets():
    result = panel()
    assert result["max_observation_error"] <= 3e-6
    assert result["max_opening_command_error"] <= 1e-5


def test_archived_outcomes_include_all_failures_and_short_recordings():
    from playgrad.files import read, sha
    from playgrad.viewer_transfer import catalog

    report = read("reports/viewer-specialists/decisions.json")
    for name in ("playgrad/viewer_transfer.py", "scripts/transfer_infer.py"):
        assert report["source_sha256"][name] == sha(name)
    rows = report["rows"]
    assert len({(r["task"], r["job"]) for r in rows}) == len(rows) == 104
    for row in rows:
        source = catalog()[row["task"]][row["job"]]
        assert row["actor_sha256"] == source["weights"]
        assert row["original"] == source["final"]
        for backend in ("mujoco_cpu", "mujoco_cpu_planar"):
            fixed = row[backend]["fixed"]
            assert fixed["steps"] <= source["final"]["steps"]
            assert fixed["max_delta"] == 0
            if fixed["event"] == "inputs ended":
                assert fixed["steps"] == source["final"]["steps"]
    for backend, feedback, fixed, short in (
        ("mujoco_cpu", 98, 94, 8),
        ("mujoco_cpu_planar", 103, 102, 2),
    ):
        assert (
            sum(r[backend]["feedback"]["event"] == r["original"]["event"] for r in rows)
            == feedback
        )
        assert (
            sum(r[backend]["fixed"]["event"] == r["original"]["event"] for r in rows)
            == fixed
        )
        assert (
            sum(r[backend]["fixed"]["event"] == "inputs ended" for r in rows) == short
        )


def test_reject_incompatible_and_unknown():
    import pytest

    from playgrad import agent, runtime
    from playgrad.viewer_transfer import recording

    start = runtime.reset(runtime.THRUST)
    for choice in ("transfer-../arm", "transfer-arm-001", "transfer-large-001"):
        with pytest.raises(ValueError):
            recording(runtime.THRUST, choice)
        with pytest.raises(ValueError):
            agent.action(runtime.THRUST, start, choice)


def browser(host, folder):
    from playwright.sync_api import sync_playwright

    def trace():
        with page.expect_download() as saved:
            page.click("#trace")
        return json.loads(saved.value.path().read_text())["frames"]

    def run(button):
        page.click(button)
        page.wait_for_selector("#agent:enabled")
        assert page.inner_text("#error") == ""

    choice = "transfer-h4-disk-001"
    task = "kinetix/s/h4_thrust_aim"
    with sync_playwright() as driver:
        chromium = driver.chromium.launch()
        page = chromium.new_page(viewport={"width": 1460, "height": 1050})
        page.set_default_timeout(35000)
        errors = []
        calls = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on(
            "request",
            lambda r: calls.append(r.url) if r.url.endswith("/agent") else None,
        )
        page.goto(f"{host}/?task={task}&policy={choice}")
        page.wait_for_selector("#reference:visible")
        assert "disk correction" in page.inner_text("#sourceTask")
        assert page.input_value("#physics") == "mujoco_cpu"
        recording = page.request.post(
            host + "/reference", data={"task": task, "policy": choice}
        ).json()
        assert recording["final"]["event"] == "goal"
        assert (
            page.request.post(
                host + "/reference", data={"task": task, "policy": "../other"}
            ).status
            == 400
        )
        assert (
            page.request.post(
                host + "/reference", data={"task": task, "policy": "transfer-arm-001"}
            ).status
            == 400
        )
        run("#agent")
        local = trace()
        assert len(calls) == len(local) - 1 == 256
        assert local[-1]["state"]["truncated"]
        assert "No original input" in page.inner_text("#difference")
        assert local[1]["action"] == recording["commands"][0]
        page.locator("#frame").evaluate(
            "el=>{el.value=26;el.dispatchEvent(new Event('input'))}"
        )
        page.locator("article").screenshot(path=folder / "feedback.png")
        run("#fixed")
        controlled = trace()
        assert len(calls) == 256
        assert [r["action"] for r in controlled[1:]] == recording["commands"]
        assert all(r["source"] == "recorded" for r in controlled[1:])
        assert controlled[-1]["state"]["event"] == 1
        assert "Fixed inputs" in page.inner_text("#localScore")
        page.locator("article").screenshot(path=folder / "fixed.png")
        page.select_option("#branches", "0")
        assert trace() == local
        page.set_viewport_size({"width": 390, "height": 820})
        with page.expect_navigation():
            page.select_option("#physics", "mujoco_cpu_planar")
        page.wait_for_selector("#reference:visible")
        assert page.input_value("#policy") == choice
        assert page.input_value("#physics") == "mujoco_cpu_planar"
        run("#agent")
        planar = trace()
        assert planar[-1]["state"]["backend"] == "mujoco_cpu_planar"
        assert len(planar) == 27 and planar[-1]["state"]["event"] == 1
        assert "MuJoCo + planar" in page.inner_text("#localScore")
        assert "Max active control difference" in page.inner_text("#difference")
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.locator("section").screenshot(path=folder / "planar.png")
        assert not errors, errors
        chromium.close()


def test_browser(tmp_path):
    from playgrad import runtime, viewer

    with viewer.server(runtime.THRUST, "127.0.0.1", 0) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            subprocess.run(
                [
                    ".venv-player/bin/python",
                    __file__,
                    "--browser",
                    f"http://127.0.0.1:{http.server_port}",
                    str(tmp_path),
                ],
                check=True,
                timeout=110,
            )
        finally:
            http.shutdown()


if __name__ == "__main__":
    if sys.argv[1] == "--browser":
        browser(sys.argv[2], Path(sys.argv[3]))
        sys.exit()
    if sys.argv[1] == "--screens":
        test_browser(Path(sys.argv[2]))
        sys.exit()
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    result = panel(full=True)
    from playgrad.files import sha

    result["source_sha256"] = {
        f: sha(f)
        for f in (
            "playgrad/viewer_transfer.py",
            "scripts/transfer_infer.py",
            "playgrad/levels.py",
            "playgrad/planar.py",
            "playgrad/planar_kernels.py",
            "playgrad/observations.py",
            "playgrad/_kinetix_features.py",
            "reports/official/cross-level/summary.json",
            "reports/official/cross-level/large/summary.json",
            "upstream/NablaPO/src/nablapo/policy/load.py",
        )
    }
    (out / "decisions.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print({k: v for k, v in result.items() if k != "rows"})
