"""Branch replay across the local catalog, CLI, and actual inspector in Chromium."""

import json
import subprocess
import sys
import threading
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def session(task, backend=None):
    from playgrad import runtime
    from playgrad.branch_archive import state_hash
    from playgrad.compare import idle

    seed = 42
    root = runtime.reset(task, seed, backend=backend)
    action = idle(task)

    # Travel across the same JSON boundary as a browser, independently of the codec.
    def wire(x):
        v = float(x)
        return int(v) if v.is_integer() else v

    child = runtime.step(task, json.loads(json.dumps(root), parse_float=wire), action)
    row = {"action": action, "source": "manual", "sha256": state_hash(child)}
    return {
        "task": task,
        "seed": seed,
        "backend": backend,
        "policy": None,
        "camera": 0,
        "root": state_hash(root),
        "branch": 1,
        "index": 1,
        "branches": [
            {"name": "Original", "parent": None, "at": 0, "steps": [row]},
            {"name": "Duplicate", "parent": 0, "at": 0, "steps": [row]},
            {"name": "Empty suffix", "parent": 1, "at": 1, "steps": []},
        ],
    }


def test_every_local_reset_and_duplicate_branch():
    from playgrad import branch_archive as a
    from playgrad import runtime

    tasks = [*runtime.TASKS, *runtime.LEVELS]
    assert len(set(tasks)) == 90
    for task in tasks:
        data = session(task)
        blob, report = a.pack(data)
        checked, opened = a.unpack(blob, task=task)
        assert checked["verified"] and report["branches"] == 3
        assert report["decisions"] == report["snapshots"] == 2
        assert opened["branches"][0]["steps"] == opened["branches"][1]["steps"]
        assert opened["branches"][2]["steps"] == []


def test_planar_memory_and_physics():
    import pytest

    from playgrad import branch_archive as a
    from playgrad import runtime as r

    blob, _ = a.pack(session(r.THRUST, r.PLANAR))
    with pytest.raises(ValueError, match="mujoco_cpu_planar"):
        a.unpack(blob, task=r.THRUST)
    _, opened = a.unpack(blob, task=r.THRUST, backend=r.PLANAR)
    for key in ["contact_impulses", "joint_impulses"]:
        assert (
            key in opened["root"] and key in opened["branches"][0]["steps"][0]["state"]
        )


def _edit(blob, member, transform, *, rehash=True):
    from playgrad import branch_archive as a

    with ZipFile(BytesIO(blob)) as z:
        files = {k: z.read(k) for k in z.namelist()}
    files[member] = transform(files.get(member))
    if rehash:
        h = json.loads(files["manifest.json"])
        h["sha256"] = {k: a.digest(files[k]) for k in a.PAYLOAD}
        files["manifest.json"] = a._json(h)
        files["manifest.sha256"] = a.digest(files["manifest.json"]).encode()
    output = BytesIO()
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as z:
        for k, v in files.items():
            z.writestr(k, v)
    return output.getvalue()


def test_forged_state_samples_actions_and_structure(tmp_path):
    import pytest

    from playgrad import branch_archive as a
    from playgrad import runtime as r

    data = session(r.THRUST)
    blob, _ = a.pack(data)
    member = "snapshots.json"
    with pytest.raises(ValueError, match="checksum"):
        a.unpack(_edit(blob, member, lambda _: b"{}", rehash=False))
    for member in ("snapshots.json", "samples.npy", "policy-memory.json"):
        with pytest.raises(ValueError, match="Regenerated evidence"):
            a.unpack(_edit(blob, member, lambda _: b'{"altered":true}'))
    with pytest.raises(ValueError, match="Invalid archive members"):
        a.unpack(_edit(blob, "../escape", lambda _: b""))
    with pytest.raises(ValueError, match="Unreadable"):
        a.unpack(blob[:96])

    def change_action(raw):
        rows = [json.loads(line) for line in raw.splitlines()]
        rows[1]["action"][4] = 1
        return b"".join(a._json(row) + b"\n" for row in rows)

    bad = tmp_path / "bad.zip"
    bad.write_bytes(_edit(blob, "index.jsonl", change_action))
    out = tmp_path / "out.json"
    with pytest.raises(ValueError, match="branch 1, decision 1"):
        a.verify(bad, out)
    assert not out.exists()
    data["branches"][1]["parent"] = 1
    with pytest.raises(ValueError, match="Invalid parent"):
        a.pack(data)
    data["policy"] = "../../pilot"
    with pytest.raises(ValueError, match="Unknown inspector"):
        a.pack(data)


def test_transfer_checks_original_inputs_and_weights():
    import pytest

    from playgrad import branch_archive as a
    from playgrad import runtime as r
    from playgrad.viewer_transfer import recording

    key = "transfer-h4-matched-001"
    data = session(r.THRUST)
    ref = recording(r.THRUST, key)
    act = ref["commands"][0]
    raw = a._json(r.reset(r.THRUST))
    after = r.step(r.THRUST, a._state(raw), act)
    row = data["branches"][1]["steps"][0]
    row.update(
        source="recorded",
        policy=key,
        action=act,
        sha256=a.state_hash(after),
        policy_sha256=a.actor_hash(r.THRUST, key),
    )
    blob, _ = a.pack(data)
    a.unpack(blob)
    with ZipFile(BytesIO(blob)) as z:
        assert (
            json.loads(z.read("index.jsonl").splitlines()[1])["trajectory_sha256"]
            == ref["final"]["trajectory"]
        )
    row["action"] = [0] * 6 if any(act) else [1] * 6
    with pytest.raises(ValueError, match="Changed original command"):
        a.pack(data)
    row["policy_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Actor digest changed"):
        a.pack(data)


def inspect(host, tmp):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as driver:
        browser = driver.chromium.launch()
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(20000)

        def save(button, name):
            with page.expect_download() as download:
                page.click(button)
            download.value.save_as(tmp / name)

        def step(n):
            page.click("#step")
            page.wait_for_function(f"document.querySelector('#frame').value=={n}")

        page.goto(host)
        page.wait_for_selector("#step:enabled")
        step(1)
        step(2)
        page.locator("#frame").press("ArrowLeft")
        page.click("#fork")
        page.locator("#power").press("End")
        step(2)
        page.click("#fork")
        step(3)
        page.locator("#frame").press("ArrowLeft")
        before = page.text_content("#snapshot")
        save("#archive", "all.zip")
        save("#trace", "legacy.json")
        page.click("#reset")
        page.wait_for_function("document.querySelector('#frame').max==0")
        page.set_input_files("#sessionFile", tmp / "all.zip")
        page.wait_for_function(
            "document.querySelector('#archiveStatus').textContent.startsWith('Opened')"
        )
        assert page.input_value("#branches") == "2"
        assert (
            page.input_value("#frame") == "2"
            and page.get_attribute("#frame", "max") == "3"
        )
        assert page.text_content("#snapshot") == before
        save("#archive", "again.zip")
        assert (tmp / "all.zip").read_bytes() == (tmp / "again.zip").read_bytes()
        page.set_input_files(
            "#sessionFile",
            {"name": "bad.zip", "mimeType": "application/zip", "buffer": b"broken"},
        )
        page.wait_for_selector("#error:visible")
        assert "Unreadable" in page.text_content("#error")
        assert (
            page.input_value("#branches") == "2"
            and page.text_content("#snapshot") == before
        )
        page.select_option("#branches", "0")
        assert page.text_content("#snapshot") != before
        page.select_option("#branches", "1")
        assert page.text_content("#snapshot") == before
        page.click("#compare")
        page.wait_for_selector("#effect:visible")
        page.click("#fork")
        step(3)
        save("#archive", "continued.zip")
        page.goto(host + "?task=player1/base_2d_aim&policy=rgb")
        page.wait_for_selector("#agent:enabled")
        page.click("#agent")
        page.wait_for_function("document.querySelector('#frame').value==4")
        save("#archive", "gallery.zip")
        assert not errors, errors
        browser.close()


def test_browser_and_fresh_cli(tmp_path):
    import numpy as np
    import pytest

    from playgrad import branch_archive as a
    from playgrad import runtime, viewer

    with viewer.server(runtime.THRUST, "127.0.0.1", 0) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        try:
            subprocess.run(
                [
                    ".venv-player/bin/python",
                    __file__,
                    f"http://127.0.0.1:{http.server_port}",
                    str(tmp_path),
                ],
                timeout=80,
                check=True,
            )
        finally:
            http.shutdown()

    def replay(name):
        output = tmp_path / (name + ".result.json")
        subprocess.run(
            [
                "gamebench",
                "replay",
                "--trace",
                str(tmp_path / name),
                "--out",
                str(output),
            ],
            check=True,
            timeout=30,
        )
        return json.loads(output.read_text())

    result = replay("all.zip")
    assert (
        result["branches"] == 3
        and result["decisions"] == 4
        and result["snapshots"] == 3
    )
    with pytest.raises(FileExistsError):
        a.verify(tmp_path / "all.zip", tmp_path / "all.zip.result.json")
    assert a.state_hash(replay("legacy.json")[1]) == result["selected_sha256"]
    assert replay("continued.zip")["decisions"] == 5
    assert replay("gallery.zip")["decisions"] == 4
    with ZipFile(tmp_path / "gallery.zip") as z:
        meta = json.loads(z.read("manifest.json"))
        assert meta["actors"] == {"rgb": a.actor_hash(runtime.AIM2D, "rgb")}
        assert len(json.loads(z.read("policy-memory.json"))) == 4
        samples = np.load(BytesIO(z.read("samples.npy")), allow_pickle=False)
        assert np.allclose(samples[:, 2], [0.2, 0.4, 0.6, 0.8])


if __name__ == "__main__":
    inspect(sys.argv[1], Path(sys.argv[2]))
