"""Offline frozen-policy checks. The synthetic engine is CPU-only and deliberately nonphysical."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from playgrad.files import read, sha, write
from scripts import native_ppo_score as score
from scripts import native_ppo_score_collect as collect


def test_archived_pair(tmp_path):
    spec = score.source_record(score.FIRST)
    original = read(f"reports/official/results/{score.FIRST}/original.json")
    assert spec["training_update_sha256"] == original["update_sha256"]
    assert score.ATTEMPTS == original["attempts"] == 20
    assert score.SEED == original["evaluation_seed"] == 1
    assert spec["actors"] == [
        {k: row[k] for k in ("update", "decisions", "sha256")}
        for row in original["checkpoints"]
    ]
    copy = tmp_path / score.FIRST
    shutil.copytree(
        Path("reports/modal") / score.FIRST,
        copy,
        ignore=shutil.ignore_patterns("*.npz"),
    )
    (copy / "model-1.msgpack").write_bytes((copy / "model-0.msgpack").read_bytes())
    with pytest.raises(ValueError, match="Unverified training output"):
        score.source_record(score.FIRST, tmp_path)
    with pytest.raises(ValueError, match="matched Cartpole"):
        score.source_record("../" + score.FIRST)


def test_budget_prefix_actor_grid():
    updates = [0, 1, *range(64, 762, 64), 762]
    points = [
        {
            "update": i,
            "decisions": i * 131072,
            "optimizer_steps": i * 256,
            "params_sha256": f"{i:064x}",
        }
        for i in updates
    ]
    assert [p["update"] for p in score.checkpoint_grid(points, True)] == updates
    with pytest.raises(ValueError, match="Incomplete"):
        score.checkpoint_grid(points[:-1], True)
    points[3]["optimizer_steps"] += 1
    with pytest.raises(ValueError, match="metadata"):
        score.checkpoint_grid(points, True)


def test_simulator_and_original_are_paired(tmp_path):
    archive = Path("reports/modal/kinetix-ppo-score-001")
    results = Path("reports/official/results") / score.FIRST
    original = read(results / "original.json")
    simulator = collect.verify(archive, Path("reports"))
    assert sha(archive / "evaluation.json") == sha(results / "simulator.json")
    for k in (
        "level",
        "profile",
        "update_sha256",
        "evaluation_seed",
        "attempts",
        "steps",
        "dense_reward_scale",
    ):
        assert original[k] == simulator[k]
    for upstream, local in zip(
        original["checkpoints"], simulator["checkpoints"], strict=True
    ):
        for k in ("sha256", "decisions", "update"):
            assert local[k] == upstream[k]
        assert upstream["wins"] == local["wins"] == 0
        assert upstream["episode_lengths"] - local["episode_lengths"] == pytest.approx(
            0.4, abs=2e-6
        )

    # Re-signing the result file in the local receipt cannot hide an actor swap.
    altered = tmp_path / "altered"
    shutil.copytree(archive, altered)
    simulator["checkpoints"][0]["sha256"] = simulator["checkpoints"][1]["sha256"]
    write(altered / "evaluation.json", simulator)
    receipt = read(altered / "receipt.json")
    receipt["hashes"]["evaluation.json"] = sha(altered / "evaluation.json")
    write(altered / "receipt.json", receipt)
    with pytest.raises(ValueError, match="frozen checkpoint"):
        collect.verify(altered, Path("reports"))


def test_does_not_publish_intermediate_training_plan(tmp_path):
    def incomplete(folder, name):
        folder.mkdir()
        (folder / "plan.json").write_text("{}")
        return {"jobs": [{"check": "kinetix-ppo-first"}]}

    out = tmp_path / "score"
    with (
        patch.object(score, "_stage", incomplete),
        pytest.raises(ValueError, match="score-only"),
    ):
        score.package(out)
    assert not list(tmp_path.iterdir())
    out.mkdir()
    with pytest.raises(FileExistsError):
        score.package(out)


@pytest.mark.parametrize("endpoint", [1, 64, 512, 704, 762])
def test_supervised_prefix_uses_complete_readouts(endpoint):
    source = Path("reports/modal/kinetix-ppo-prefix-001")
    points = read(source / "update.json")["checkpoints"]
    points = [p for p in points if p["update"] <= endpoint]
    fields = dict(completed_updates=endpoint, budget_exhausted=endpoint < 762)
    assert score.checkpoint_grid(points, True, **fields)[-1]["update"] == endpoint
    with pytest.raises(ValueError, match="Incomplete"):
        score.checkpoint_grid(points[:-1], True, **fields)
    for bad in (dict(completed_updates=endpoint, budget_exhausted=endpoint == 762),
                dict(completed_updates=2, budget_exhausted=True),
                dict(completed_updates=endpoint), dict(budget_exhausted=True)):
        with pytest.raises(ValueError, match="supervised"):
            score.checkpoint_grid(points, True, **bad)


def test_legacy_prefix_preserves_score_binding(tmp_path):
    source = Path("reports/modal/kinetix-ppo-score-002")
    assert len(collect.verify(source, Path("reports"))["checkpoints"]) == 14
    altered = tmp_path / "altered"
    shutil.copytree(source, altered)
    reservation = read(altered / "reservation.json")
    reservation["plan"]["official"]["task"] = "l/mjc_walker"
    write(altered / "reservation.json", reservation)
    with pytest.raises(ValueError, match="scene or runtime"):
        collect.verify(altered, Path("reports"))


@pytest.mark.parametrize("level,endpoint", list(zip(score.LEVELS[1:], (1, 64, 704), strict=True)))
def test_supervised_source_metadata(tmp_path, level, endpoint):
    # Use a temporary receipt fixture. No model is deployed by this test.
    folder = tmp_path / "kinetix-ppo-prefix-099"
    base = Path("reports/modal/kinetix-ppo-prefix-001")
    folder.mkdir()
    reservation = read(base / "reservation.json")
    plan = reservation["plan"]
    plan["official"].update(task=level, scene=sha(f"upstream/Kinetix/kinetix/levels/{level}.json"))
    plan["jobs"][0]["task"] = level
    write(folder / "reservation.json", reservation)
    metadata = read(base / "update.json")
    points = [p for p in metadata["checkpoints"] if p["update"] <= endpoint]
    metadata.update(
        level=level, completed_updates=endpoint, budget_exhausted=True,
        history=metadata["history"][:endpoint], checkpoints=points,
    )
    write(folder / "update.json", metadata)
    evaluation = read(base / "evaluation.json")
    evaluation.update(
        task=level, updates=endpoint, decisions=points[-1]["decisions"],
        optimizer_steps=points[-1]["optimizer_steps"], update_sha256=sha(folder / "update.json"),
    )
    write(folder / "evaluation.json", evaluation)
    for name in ["effective.json", *(f"model-{p['update']}.msgpack" for p in points)]:
        shutil.copyfile(base / name, folder / name)
    receipt = read(base / "receipt.json")
    receipt["hashes"] = {p.name: sha(p) for p in folder.iterdir() if p.name != "reservation.json"}
    write(folder / "receipt.json", receipt)
    result = score.source_record(folder.name, tmp_path)
    assert result["task"] == level
    assert result["actors"][-1]["update"] == endpoint
    # Reject a stale worker that reports the planned endpoint after a budget stop.
    evaluation["updates"] = 762
    write(folder / "evaluation.json", evaluation)
    receipt["hashes"]["evaluation.json"] = sha(folder / "evaluation.json")
    write(folder / "receipt.json", receipt)
    with pytest.raises(ValueError, match="endpoint"):
        score.source_record(folder.name, tmp_path)


def exercise(level):
    sys.path.append("/work/.venv-kinetix/lib/python3.12/site-packages")
    import jax
    import numpy as np

    from playgrad import native_ppo_bridge as b
    from playgrad.engine import batch_reset
    from scripts.native_ppo_score import FIRST, evaluate

    assert jax.default_backend() == "cpu"
    batches = []

    class Fixture:
        def __init__(self, model, scene, reset):
            self.level = b.transfer.EngineTask.level(level)
            self.initial = reset

        def reset(self, n):
            return batch_reset(self.initial, n)

        def step(self, state, action):
            return jax.pure_callback(
                self.batch,
                jax.tree.map(jax.ShapeDtypeStruct.like, state),
                state,
                action,
            )

        def batch(self, state, action):
            # Vary first episode lengths and poison any extra episodes.
            action = np.asarray(action)
            batches.append(action)
            n = action.shape[0]
            lane = np.arange(n)
            age = np.asarray(state.step) + 1
            event = np.where(age == lane + 1, np.where(lane % 2 == 0, 1, -1), 0)
            reward = np.full(n, 100 if len(batches) % 256 > 20 else 1)
            return state._replace(
                step=age,
                event=event.astype("int32"),
                reward=reward.astype("float32"),
                q=np.asarray(state.q) + action[:, :1] * 0.01,
            )

    with patch.object(b.transfer, "Engine", Fixture):
        trainer = b.native_ppo(level)
    # L-sized scenes share a network shape. Reuse two distinct real actors
    # to test scoring plumbing only, without producing performance evidence.
    actors = read(f"reports/official/results/{FIRST}/original.json")["checkpoints"]
    scores = evaluate(
        trainer,
        [
            (
                {k: actor[k] for k in ("sha256", "decisions", "update")},
                Path(f"reports/modal/{FIRST}/model-{i}.msgpack"),
            )
            for i, actor in enumerate(actors)
        ],
    )
    assert len(scores) == 2
    for row in scores:
        assert row["wins"] == 10
        assert row["episode_lengths"] == row["episode_returns"] == 10.5
    assert np.shape(batches) == (512, 20, 6)
    assert np.isfinite(batches).all()
    assert not np.array_equal(batches[0], batches[256])


def test_upstream_scoring_with_cpu_fixture():
    # This nonphysical fixture only imports the public engine API. Use the
    # pinned source checkout so the test also works without a local build.
    root = Path.cwd()
    env = dict(
        os.environ,
        WANDB_MODE="disabled",
        JAX_PLATFORMS="cpu",
        PYTHONPATH=os.pathsep.join(str(root / p) for p in (
            ".", "upstream/Kinetix", "upstream/NablaPO/src", "upstream/NablaEngine-bench/src",
        )),
    )
    subprocess.run([sys.executable, __file__], env=env, check=True, timeout=150)


if __name__ == "__main__":
    for task in score.LEVELS:
        exercise(task)
