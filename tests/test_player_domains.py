"""Opt-in scene, camera and appearance stream regressions."""

import gzip
import json

import pytest

from playgrad import runtime
from playgrad.files import read
from playgrad.player_episode import Episode
from reference.player_domains import GAMES, OUT, probes
from scripts.player_domains import evaluate


@pytest.mark.parametrize("game", sorted(GAMES))
def test_combined_capture_and_branching(game):
    capture = json.loads(gzip.decompress((OUT / (game + ".json.gz")).read_bytes()))
    for ep, expected in zip(
        capture["episodes"], probes(game, capture["spec"]), strict=True
    ):
        assert all(ep[k] == v for k, v in expected.items())
        assert "error" not in ep
    task = "player1/" + game
    env = Episode(task)
    baseline = env.reset()
    opts = {
        "domain_scene_profile": "perturbed",
        "domain_scene_seed": 391,
        "domain_camera_profile": "perturbed",
        "domain_appearance_profile": "perturbed",
    }
    initial = env.reset(19, opts)
    saved = json.dumps(initial)
    next_state = env.step({})
    assert saved == json.dumps(initial)
    branch = Episode(task)
    branch.state = json.loads(saved)
    assert json.dumps(branch.step({})) == json.dumps(next_state)
    assert env.reset(19, opts) == initial
    assert env.reset() == baseline


def test_invalid_profiles():
    env = Episode(runtime.AIM)
    for opts in (
        {"domain_camera_profile": "other"},
        {"domain_scene_seed": 2**32},
        {"domain_camera_seed": True},
        {"domain_appearance_seed": -1},
    ):
        with pytest.raises(ValueError):
            env.reset(77, opts)


def test_appearance_isolation_and_zoom():
    env = Episode("player1/base_3d_drive_lane")
    baseline = env.reset()
    varied = env.reset(options={"domain_appearance_profile": "perturbed"})
    assert baseline["rng"] == varied["rng"]
    assert baseline["coins"][0]["spin"] != varied["coins"][0]["spin"]
    assert [c["lane"] for c in baseline["coins"]] == [
        c["lane"] for c in varied["coins"]
    ]
    env = Episode(runtime.AIM2D)
    plain = env.reset(47)
    adjusted = env.reset(47, {"domain_camera_profile": "perturbed"})
    assert plain["target"] == adjusted["target"]
    result = env.step({"mouse": {"dx": 100}})
    assert result["cursor"][0] == pytest.approx(569 + 113.8 / adjusted["zoom"])


@pytest.mark.parametrize(
    "fresh, name, count",
    [(False, "player-domains", 48), (True, "player-combined", 128)],
)
def test_native_evidence(fresh, name, count):
    report = evaluate(fresh)
    stored = read("reports/" + name + ".json")
    # Numeric maxima can differ by a few ulps across CPU architectures.
    for game, results in report["games"].items():
        assert results["source"] == stored["games"][game]["source"]
        for key, row in results["cases"].items():
            previous = stored["games"][game]["cases"][key]
            for field in ("options", "steps", "seed", "terminated", "truncated"):
                assert row[field] == previous[field]
    assert (
        stored["matched_steps_and_rewards"]
        == stored["matched_final_projection"]
        == count
    )
    assert report["count"] == report["replayed"] == count
    assert report["matched_steps_and_rewards"] == count
    assert report["matched_final_projection"] == count
