"""Read only public CPU evidence or isolated throwaway training outputs."""

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from scripts.wandb_local import CPU_PPO_FAMILIES, PILOTS, record, records


@pytest.fixture(scope="module")
def archive():
    items = list(records())
    by_id = {r["id"]: r for r in items}
    suffixes = ["matched", "upstream", *(f"matched-{f}" for f in CPU_PPO_FAMILIES)]
    new = set(by_id) & {f"cpu-kinetix-ppo-first-{p}" for p in suffixes}
    assert len(items) == len(by_id) == 20 + len(new)
    return by_id


def test_public_inventory(archive):
    for key, item in archive.items():
        assert key.startswith("cpu-") and item["group"] in ("exploratory", "diagnostic")
        assert item["job_type"]
        for meta in ("config", "summary"):
            assert all(type(v) in (float, int, str, bool) for v in item[meta].values())
        files = item["files"]
        assert files == sorted(set(files))
        for f in files:
            assert f.is_relative_to("reports") and "modal" not in f.parts
            assert f.resolve() == Path.cwd() / f and f.is_file()
            assert f.suffix in {".npz", ".msgpack", ".toml", ".json", ".jsonl"}
            assert f.name not in {
                "terminal.json",
                "samples.npz",
                "rollout.npz",
                "dataset.json",
            }
        history = item["history"]
        assert [r["update"] for r in history] == sorted({r["update"] for r in history})
        assert all(
            len(row) > 1
            and all(type(v) in (int, float) and math.isfinite(v) for v in row.values())
            for row in history
        )
        assert "/work/" not in json.dumps(item, default=str, allow_nan=False)
    assert archive["cpu-bridge-release"]["summary"]["checkpoint_files"] == 0
    assert archive["cpu-bridge-release"]["summary"]["interrupted_after_first_log"]
    assert archive["cpu-level-epochs"]["summary"]["checkpoint_files"] == 74
    assert [x["update"] for x in archive["cpu-level-epochs"]["history"]] == [8]
    assert [x["update"] for x in archive["cpu-pilot-aim"]["history"]] == [
        0,
        *range(1, 128, 16),
        128,
    ]


def test_ppo_and_critic_step_semantics(archive):
    dense = archive["cpu-original-ppo-dense"]
    assert [r["update"] for r in dense["history"]] == list(range(33))
    assert dense["history"][-1]["decisions"] == 65536
    assert dense["history"][-1]["evaluation/episode_solve_rates"] == pytest.approx(0.6)
    assert dense["summary"]["checkpoint_files"] == 33
    assert len(set(dense["files"]) & set(archive["cpu-original-ppo"]["files"])) == 6
    assert "config.json" not in [f.name for f in dense["files"]]
    assert dense["config"]["seed"] == 0
    for key in ("cpu-critic-free-dense", "cpu-critic-free-run"):
        item = archive[key]
        assert [r["update"] for r in item["history"]] == list(range(16))
        assert item["history"][-1]["evaluation/fresh/successes"] == 7
        assert item["summary"]["decisions"] == 65536
        assert item["summary"]["fitted_decisions"] == 65520


def test_first_ppo_rollout(archive):
    cases = [(f"first-{p}", p, p, "l/h4_cartpole") for p in ("matched", "upstream")]
    cases.extend((f"{f}/cpu", f"matched-{f}", "matched", level) for f, level in CPU_PPO_FAMILIES.items())
    for subdir, suffix, profile, level in cases:
        root = Path("reports/official/families/ppo") / subdir
        name = "cpu-kinetix-ppo-first-" + suffix
        if not (root / "update.json").is_file():
            assert name not in archive
            continue
        item = archive[name]
        cfg = item["config"]
        assert cfg["level"] == level and cfg["source"] == "original"
        assert cfg["profile"] == profile and cfg["history_axis"] == "rollout_update"
        assert "checkpoint_download_dir" not in cfg
        assert cfg["num_train_envs"] == 2048 and cfg["num_steps"] == 64
        assert [r["update"] for r in item["history"]] == [0, 1]
        assert item["history"][1]["optimizer_steps"] == 256
        assert item["history"][1]["decisions"] == 131072
        assert "train/returned_episode_solved" in item["history"][1]
        files = set(item["files"])
        assert (
            set(root.glob("model-[01].msgpack")) | set(root.glob("state-[01].npz"))
            <= files
        )
        assert item["summary"]["checkpoint_files"] == 4
        expected = {
            "state_schema.json", "initial.json", "compile.json", "update.json",
            "model-0.msgpack", "model-1.msgpack", "state-0.npz", "state-1.npz",
        }
        if (root / "original.json").is_file():
            expected.add("original.json")
        assert files == {root / name for name in expected}
        if root / "original.json" in files:
            assert cfg["attempts"] == 20
            assert all("native/episode_solve_rates" in row for row in item["history"])


def test_first_ppo_rejects_swapped_scene(tmp_path, monkeypatch):
    base = Path("reports/official/families/ppo")
    wrong = tmp_path / base / "walker/cpu"
    wrong.mkdir(parents=True)
    shutil.copyfile(base / "settings.json", tmp_path / base / "settings.json")
    shutil.copyfile(base / "first-matched/update.json", wrong / "update.json")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Wrong Kinetix configuration"):
        list(records())


@pytest.mark.parametrize("path", [*PILOTS, "player-epoch", "level-epoch-example"])
def test_automatic_and_archive_ids_match(path, archive):
    run = record(Path("reports") / path)
    assert run == archive["cpu-" + path.replace("/", "-")]


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    src = Path("reports/pilot/craft").absolute()
    monkeypatch.chdir(tmp_path)
    out = Path("runs/another-run")
    shutil.copytree(src, out)
    return out


def test_local_postflight_ignores_unrelated_files(fresh):
    for name in ("download.npz", "training.py", "worker.log", "config.json"):
        (fresh / name).write_text("not training output")
    first = record(fresh)
    assert first["id"].startswith("cpu-pilot-craft-")
    assert "another-run" not in first["id"]
    assert first["files"] == [fresh / "evaluation.json", fresh / "policy.npz"]
    (fresh / "original.json").write_text('{"score":1.0}')
    enriched = record(fresh)
    assert enriched["id"] == first["id"]
    assert fresh / "original.json" in enriched["files"]
    terminal = fresh / "terminal.json"
    data = json.loads(terminal.read_text())
    data["started_unix"] += 1
    terminal.write_text(json.dumps(data))
    assert record(fresh)["id"] != first["id"]
    data["status"] = "failed"
    terminal.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        record(fresh)


def test_reject_untrusted_paths_or_links(fresh):
    alias = Path("reports/alias")
    alias.parent.mkdir()
    alias.symlink_to(fresh.absolute(), target_is_directory=True)
    for path in (
        fresh.absolute(),
        alias,
        "../reports",
        "reports/modal/x",
        "upstream/foreign",
        "runs/.private",
    ):
        with pytest.raises(ValueError):
            record(Path(path))
    (fresh / "policy.npz").rename("foreign.npz")
    (fresh / "policy.npz").symlink_to(Path("foreign.npz").absolute())
    with pytest.raises(ValueError):
        record(fresh)


def test_refuse_private_metadata_even_in_compressed_model(fresh):
    entry = fresh / "original.json"
    for value in ({"path": "/home/example/output"}, {"api_key": "example"}):
        entry.write_text(json.dumps(value))
        with pytest.raises(ValueError, match="private field"):
            record(fresh)
    entry.unlink()
    metadata = np.frombuffer(b'{"path":"/private/example"}', dtype=np.uint8)
    np.savez_compressed(fresh / "policy.npz", __meta__=metadata)
    with pytest.raises(ValueError, match="private field"):
        record(fresh)
