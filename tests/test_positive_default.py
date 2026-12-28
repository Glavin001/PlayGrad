"""Verify the full action and score chain without the network or upstream checkpoints."""

import numpy as np
import pytest

from playgrad.files import read, sha
from playgrad.runtime import replay
from scripts.kinetix_matrix_policy import signature
from scripts.positive_cases import AGENTS
from scripts.positive_default import (
    ORIGINAL,
    PINBALL,
    PRIOR,
    ROOT,
    pinball_wins,
    summarize,
)

ARCHIVE = PRIOR.parent / "positive-default"


def test_pinball_uses_pinned_settings_and_real_episode_prefixes():
    original = read(ORIGINAL)
    saved = read(ARCHIVE / "native.json")
    assert original["prng_key"] == saved["key"] == 1
    assert saved["agents"].keys() == set(AGENTS)
    rows, unconfirmed = pinball_wins(ARCHIVE, original)
    assert unconfirmed == {("sfl-1m-envs", 6)}
    assert len(rows) == 3
    with (
        np.load(ARCHIVE / "actions.npz", allow_pickle=False) as recovered,
        np.load(ROOT / "actions.npz", allow_pickle=False) as reference,
    ):
        for index, agent in enumerate(AGENTS):
            row = saved["agents"][agent]
            commands = recovered[agent]
            lengths = np.asarray(row["available_decisions"])
            assert len(lengths) == original["attempts_per_level"] == 20
            assert (lengths > 0).all() and (lengths <= 256).all()
            assert commands.dtype == np.float32
            assert np.isin(commands[..., :4], [-1, 0, 1]).all()
            assert np.isin(commands[..., 4:], [0, 1]).all()
            assert (commands[np.arange(256) >= lengths[:, None]] == 0).all()
            np.testing.assert_array_equal(
                commands[:, 0], reference[PINBALL][index * 20 : (index + 1) * 20, 0]
            )
            assert row["batch_size"] == 40
            assert row["archived_wins"] == len(row["discrete_wins"])
            assert row["continuous"]["wins"] == [
                i for i in row["discrete_wins"] if (agent, i) not in unconfirmed
            ]
            for i in row["continuous"]["wins"]:
                assert row["discrete_return"][i] == pytest.approx(
                    1 + 2 * (row["continuous"]["return"][i] - 1), abs=1e-5
                )


def test_all_previous_misses_and_scalar_replays(tmp_path):
    expected = read(ARCHIVE / "summary.json")
    actual = summarize(ARCHIVE, tmp_path)
    assert actual == expected
    assert list(expected["levels"]) == read(PRIOR / "summary.json")["misses"]
    assert len(expected["levels"]) == 24
    assert (
        sum(sum(r["native_sfl_wins"].values()) for r in expected["levels"].values())
        == 21
    )
    assert "l/h17_unicycle" in expected["new_shared"]
    for name in expected["new_shared"]:
        ref = expected["levels"][name]["example"]
        stored = ARCHIVE / ref["path"]
        assert sha(stored) == ref["sha256"]
        example = read(stored)
        a = example["actions"]
        b = example["original_actions"]
        n = min(len(a), len(b))
        assert a[:n] == b[:n]
        row = example["result"]
        assert row["outcome"] == "goal"
        assert row["original_steps"] == len(b) and row["port_steps"] == len(a)
        assert row["actions_sha256"] == signature(np.float32(b))
        final = replay(example["task"], example["state"], a)[-1]
        assert final["event"] == 1 and final["terminated"] and not final["truncated"]
        assert final["score"] == pytest.approx(row["port_return"], abs=1e-5)


def test_independent_jax2d_example_replay():
    proof = read(ARCHIVE / "examples-original.json")
    summary = read(ARCHIVE / "summary.json")
    assert proof["summary_sha256"] == sha(ARCHIVE / "summary.json")
    assert proof["source_sha256"] == sha("reference/positive_examples.py")
    assert proof["results"].keys() == set(summary["new_shared"])
    for name, measured in proof["results"].items():
        example = summary["levels"][name]["example"]
        assert measured["example_sha256"] == example["sha256"]
        expected = read(ARCHIVE / example["path"])["result"]
        assert measured["goal_step"] == expected["original_steps"]
        assert measured["batch_goal_step"] == measured["goal_step"]
        assert measured["batch_size"] == 20
        assert measured["batch_return"] == pytest.approx(
            expected["original_return"], abs=1e-5
        )
        delta = abs(measured["return"] - expected["original_return"])
        assert delta == measured["single_return_abs_delta"]
        assert (delta <= 1e-5) == measured["single_return_within_1e_minus_5_abs"]
