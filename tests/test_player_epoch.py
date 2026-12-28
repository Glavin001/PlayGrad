"""Native-command masks, same-panel replay and real midpoint restore."""

import gzip
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad import mixed, ppo
from playgrad import player_epoch as epoch
from playgrad import player_policy as pp
from playgrad.files import read, sha
from playgrad.player_episode import Episode

RUN = Path("reports/player-epoch")


def test_panel_inventory_and_logs():
    report = read(RUN / "evaluation.json")
    terminal = read(RUN / "terminal.json")
    assert (
        terminal["status"] == "completed"
        and terminal["elapsed_seconds"] < terminal["work_seconds"] <= 540
    )
    for file, digest in report["artifact_sha256"].items():
        assert sha(RUN / file) == digest
    assert (
        set(report["tasks"])
        == set(pp.TASKS)
        == {
            "player1/" + row["game_id"]
            for row in read("locks/inventory.json")["player1"]
        }
    )
    assert report["epochs"] == 1 and report["training_decisions"] == 2048
    assert max(report["export_error"]) <= 1e-4
    with np.load(RUN / "rollout.npz", allow_pickle=False) as data:
        training_seeds = set(data["seed"].ravel())
        assert np.all(
            np.take_along_axis(data["mask"], data["indices"] + pp.OFFSETS[:-1], -1)
        )
        done = data["terminated"] | data["truncated"]
        assert not np.any(data["terminated"] & data["truncated"])
        assert np.array_equal(data["age"][1:] == 0, done[:-1])
        assert np.array_equal(data["seed"][1:] != data["seed"][:-1], done[:-1])
    logs = json.loads(gzip.decompress((RUN / "scores.json.gz").read_bytes()))
    assert len(logs) == len(pp.TASKS) * epoch.PANEL * 3
    assert (
        sum(len(log["actions_rewards"]) for log in logs)
        == report["evaluation_decisions"]
    )
    seen = set()
    for task in pp.TASKS:
        groups = report["evaluation"][task]
        assert set(groups) == {"wait", "initial", "trained"}
        for mode, group in groups.items():
            for i, ep in enumerate(group["episodes"]):
                key = (task, mode, ep["seed"])
                assert key not in seen and ep["seed"] not in training_seeds
                seen.add(key)
                assert ep["seed"] == epoch.seed_for(task, i, False)
                assert ep["terminated"] != ep["truncated"]
                assert ep["steps"] == epoch.CAP or ep["reason"] == "obstacle_collision"
    assert seen == {(row["task"], row["mode"], row["seed"]) for row in logs}


def test_native_replays():
    logs = json.loads(gzip.decompress((RUN / "scores.json.gz").read_bytes()))
    meta = read(RUN / "evaluation.json")
    for log in logs:
        task, mode, seed = log["task"], log["mode"], log["seed"]
        if seed != epoch.seed_for(task, 0, False) and not task.endswith(
            "arcade_planar"
        ):
            continue
        env = Episode(task, epoch.CAP)
        s = env.reset(seed, {"difficulty": epoch.difficulty(task)})
        for command, reward in log["actions_rewards"]:
            if mode != "wait":
                assert pp.action(RUN, task, s, 0 if mode == "initial" else 8) == command
            s = env.step(command)
            assert s["reward"] == pytest.approx(reward, abs=1e-5)
        ep = next(
            e for e in meta["evaluation"][task][mode]["episodes"] if e["seed"] == seed
        )
        assert s["score"] == pytest.approx(ep["return"])
        assert s["terminated"] == ep["terminated"] and s["truncated"] == ep["truncated"]
        with pytest.raises(RuntimeError):
            env.step({})


def test_control_mapping_and_mask_gradient():
    env = Episode(pp.BOOK)
    state = env.reset(42)
    mask, slots = pp.choices(pp.BOOK, state)
    i = next(i for i, slot in enumerate(slots) if slot[0] == "book_toggle")
    pick = np.zeros(len(pp.SIZES), np.int32)
    pick[-1] = 2 * i + 1
    cmd = pp.command(pp.BOOK, state, pick)
    assert "mouse" in cmd and "kind" not in cmd
    opened = env.step(cmd)
    assert opened["book_open"] and opened["reward"] == 1
    assert pp.choices(pp.BOOK, opened)[0].sum() > mask.sum()
    pick[0] = 1
    with pytest.raises(ValueError, match="masked"):
        pp.command(pp.BOOK, state, pick)
    idx = np.zeros(len(pp.SIZES), np.int32)
    move = Episode(pp.SPEAR)
    spear = move.reset()
    idx[3] = 2
    for _ in range(2):
        spear = move.step(pp.command(pp.SPEAR, spear, idx))
    assert spear["charge"] == pytest.approx(0.4)
    idx[3] = 0
    assert move.step(pp.command(pp.SPEAR, spear, idx))["charge"] == 0
    logits = jnp.zeros(sum(pp.SIZES))
    grad = jax.grad(lambda x: epoch.likelihood(x, mask, idx))(logits)
    assert (
        np.isfinite(grad).all() and np.all(grad[~mask] == 0) and np.any(grad[mask] != 0)
    )


def test_balanced_sampler_and_resume():
    with np.load(RUN / "rollout.npz", allow_pickle=False) as rows:
        data = jax.device_put(
            {
                k: rows[k].reshape(2048, -1)
                if k in ("obs", "indices", "mask")
                else rows[k]
                for k in ("obs", "indices", "mask", "adv", "target", "old_logp")
            }
        )
    template = {**epoch.initialize(0), "order": jnp.zeros((8, 256), jnp.int32)}
    run = ppo.restore(RUN / "ckpt/full_000004.npz", template, 4)
    expected = ppo.restore(RUN / "ckpt/full_000008.npz", template, 8)
    order = np.asarray(run["order"])
    np.testing.assert_array_equal(np.sort(order.ravel()), np.arange(2048))
    for indices in order:
        np.testing.assert_array_equal(
            np.asarray(data["obs"])[indices, :16].sum(0), np.full(16, 16)
        )
    for indices in order[4:]:
        run, _ = epoch.update(run, jax.tree.map(lambda a, ix=indices: a[ix], data))
    assert mixed.identical(run, expected)
