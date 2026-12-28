"""Control-local derivatives and frozen forward evidence, with no GPU dependency."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.files import read
from playgrad.player_episode import Episode
from playgrad.player_gradients import camera_path
from scripts import player_gradients as p
from scripts.player_gradient_forward import forward_signatures


def test_unmodified_forward_hashes():
    assert forward_signatures(legacy_clock=True) == read("reports/player-gradients-forward.json")
    assert forward_signatures() == read("reports/player-duration/native-forward.json")


@pytest.mark.parametrize("mode", ("legacy", "native"))
def test_full_chase_state_includes_animation(mode):
    hashes = forward_signatures(legacy_clock=mode == "legacy", include_animation=True)
    assert hashes["base_3d_navigate_chase"] == read("reports/player-chase/extended-forward.json")[mode]


def test_coverage_and_signal_labels():
    report = read(p.REPORT)
    ids = {g["game_id"] for g in read("locks/inventory.json")["player1"]}
    assert report["native"] == {g: p.classify(g) for g in ids}
    assert len(ids) == 16 and len(report["probes"]) == 11
    assert report["native"]["base_3d_drive"]["classification"] == "discrete"
    assert report["relaxed"]["kernel"] == p.RELAXED
    assert report["backend"] == "cpu"
    assert report["gate"] == p.gates(report["probes"])
    for game, horizons in report["probes"].items():
        assert set(horizons) == set(map(str, p.HORIZONS))
        for h, row in horizons.items():
            assert report["gate"][game][h]
            assert row["max_forward_error"] < 1e-5
            if game == p.AIM:
                assert row["native_reward_nonzero"] == row["count"] // 2
                assert not row["signals"]["native_reward"]["nonzero"]
            if game == p.GALLERY:
                assert row["signals"]["native_reward"]["nonzero"] == row["count"]


def test_choose_before_ad():
    fd = np.array([[[1.0, 0.0], [1.0, 0.1], [1.0, 0.1]]] * 3)
    switches = np.array([[False, False, False], [True, False, False], [False, True, False]])
    idx = p.choose(fd, switches)
    np.testing.assert_array_equal(idx, [[0, 1], [1, 1], [-1, -1]])
    wrong = p.stats(fd[:, :, 0], -np.ones(3), idx[:, 0])
    assert wrong["wrong"] == 2 and wrong["unavailable"] == 1
    with pytest.raises(FloatingPointError):
        p.stats(fd[:, :, 0], np.full(3, np.nan), idx[:, 0])


@pytest.mark.parametrize("game", p.REPRESENTATIVE)
def test_real_port_tangents(game):
    row = p.run(game, 4, 8, 1298)
    assert row["disconnected_max"] == 0
    for output in ("state", "observation"):
        m = row["signals"][output]
        assert m["finite"] == m["nonzero"] == m["stable"] == 8
        assert m["within"] == 1.0


def test_movement_uses_real_preset_and_fixed_keyboard():
    episode = Episode("player1/" + p.MOVE, 1)
    initial = episode.reset(42, {"control_move_scale": 0.9, "control_look_gain_scale": 1.17})
    final = episode.step({"key_hold": ["w", "d"], "mouse": {"dx": -75, "dy": 205}})
    assert final["truncated"] and not final["terminated"]
    assert not final["blocked"]
    u = jnp.array([[-0.075, 0.205]])
    axes = jnp.ones((1, 2))

    def advance(mouse, keys):
        return camera_path(p.MOVE, initial, mouse, [12], keys)[-1]

    np.testing.assert_allclose(
        advance(u, axes), [final[k] for k in ("yaw", "pitch", "x", "z")], atol=1e-6
    )
    np.testing.assert_array_equal(jax.jacrev(advance, 1)(u, axes), 0.0)
    assert abs(jax.jacrev(advance, 0)(u, axes)[2, 0, 0]) > 0.1
    with pytest.raises(ValueError):
        camera_path(p.MOVE, initial, u, axes=axes)
    with pytest.raises(ValueError):
        p.replay(p.MOVE, final, u)


def test_crossings_are_recorded_outside_smooth_panel():
    events = p.hard_cases()
    assert events["angular_hit_reward"] == [1, 0]
    assert events["wall_accepted_ticks"] == [1, 2]
    assert events["visibility"] == events["pitch_clamp"] == [True, False]
    assert events["obstacle"] == {"reward": 0, "accepted_ticks": 0, "position_gradient": 0}
    assert events["clicks"] == {"miss": 0, "wait": 0, "aim_first": 0, "delayed": 1.1}


def test_equal_size_gradient_steps_improve_real_score():
    row = p.gallery_step_test(0.99, 16)
    assert row["gradient"]["mean_change"] > 0 > row["opposite"]["mean_change"]
    assert row["gradient"]["mean_change"] > row["random"]["mean_change"]
    assert not row["gradient"]["switched"] and row["opposite"]["switched"] == 16
    assert row["gradient"]["zero_fraction"] == row["gradient"]["wrong_fraction"] == 0
