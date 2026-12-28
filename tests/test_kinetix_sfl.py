import numpy as np
import pytest

from playgrad.files import read
from scripts import kinetix_sfl_fetch as weights
from scripts.kinetix_sfl_cpu import Attempts, decode
from scripts.kinetix_sfl_report import original_rows, summarize


def test_discrete_mapping():
    np.testing.assert_array_equal(decode(np.array([[0, 1, 2, 2, 1, 0]])), [[0, 1, -1, -1, 1, 0]])
    for wrong in ([0, 0, 0, 0, 2, 0], [-1, 0, 0, 0, 0, 0], [1.]*6, [0]*5):
        with pytest.raises(ValueError):
            decode(wrong)


def test_no_unverified_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "ROOT", tmp_path)
    folder = tmp_path/"sfl-paper"
    folder.mkdir()
    (folder/"config.json").write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        weights.checkpoint("sfl-paper")
    with pytest.raises(KeyError):
        weights.checkpoint("../outside")


def test_source_rows_are_exact_and_ordered():
    names = ["s/one", "s/two"]
    template = "Loaded model\ns/one  0.25\ns/two 0.60\nMean 0.425\n"
    assert original_rows(template, names) == {"s/one":5, "s/two":12}
    for invalid in [template.replace("0.25", "0.26"), template.replace("s/two", "s/one"),
                    template.replace("0.425", "0.525")]:
        with pytest.raises(ValueError):
            original_rows(invalid, names)
    with pytest.raises(ValueError):
        original_rows(template, names[::-1])


def test_pooled_mean_not_mean_of_group_means():
    rows = {"s/one": {"original":20, "port":19}, "m/a": {"original":0, "port":2},
            "m/b": {"original":0, "port":0}}
    result = summarize(rows, .3, .3, True)
    assert result["original"] == pytest.approx(1/3)
    assert result["port"] == pytest.approx(21/60)
    assert result["levels_over_five_points"] == 1
    assert result["both_zero"] == result["both_nonzero"] == 1


@pytest.mark.parametrize("name", ["s/h4_thrust_aim", "m/h1_car_left", "l/h4_cartpole"])
def test_shape_padding_and_scalar_parity(name):
    batch = Attempts(name, 3, 256, 13)
    state = np.zeros((3, 20, 6))
    contact = np.zeros((3, 20, 20), dtype=bool)
    action = decode([[1, 0, 2, 0, 0, 1], [0]*6, [2, 1, 0, 1, 1, 0]])
    for _ in range(8):
        contact.fill(False)
        batch.advance(action, contact)
        batch.place(state)
        np.testing.assert_array_equal(contact, contact.transpose(0, 2, 1))
        np.testing.assert_array_equal(state[:, batch.moving, :3].reshape(3, -1), batch.q)
        np.testing.assert_array_equal(state[:, batch.moving, 3:].reshape(3, -1), batch.v)
    assert batch.max_error < 1e-5
    assert batch.idx[len(batch.level.scene["env_state"]["polygon"])] == 13


def test_connected_overlap_affects_only_observation():
    corrected = Attempts("s/h2_one_wheel_car", 1, 256, 5)
    control = Attempts("s/h2_one_wheel_car", 1, 256, 5)
    control.extra = []
    a, b = (np.zeros((1, 7, 7), bool) for _ in range(2))
    commands = np.zeros((1, 6))
    corrected.advance(commands, a)
    control.advance(commands, b)
    assert a[0, 4, 5] and a[0, 5, 4] and not b[0, 4, 5]
    np.testing.assert_array_equal(corrected.q, control.q)
    np.testing.assert_array_equal(corrected.v, control.v)
    np.testing.assert_array_equal(corrected.result, control.result)


def test_recorded_action_prefixes():
    report = read("reports/kinetix_sfl_prefix.json")
    expected = set(read("locks/inventory.json")["kinetix"])
    for agent in weights.HASHES:
        levels = set()
        for size in "sml":
            group = report[size][agent]
            levels.update(group["by_level"])
            assert group["attempts"] == group["first_action_matches"] == len(group["by_level"])*20
            count = np.sum(list(group["by_level"].values()), axis=0)
            np.testing.assert_array_equal(count, group["matching_decisions"])
            assert np.all(count <= group["shared_decisions"])
        assert levels == expected


@pytest.mark.parametrize("filename", ["kinetix_sfl_original", "kinetix_sfl"])
def test_committed_sfl_scores(filename):
    results = read(f"reports/{filename}.json")
    assert results["revision"] == weights.REVISION
    for name, agent in results["agents"].items():
        assert agent["sha256"] == weights.HASHES[name]
        assert agent["legacy_entity_id"] == (name == "sfl-paper")
        levels = agent["wins_by_id"]
        assert set(levels) == set(read("locks/inventory.json")["kinetix"])
        if filename == "kinetix_sfl":
            upstream = read("reports/kinetix_sfl_original.json")["agents"][name]["wins_by_id"]
            for key, row in levels.items():
                assert row["original"] == upstream[key]["original"]
                assert len(row["outcomes"]) == 20 and set(row["outcomes"]) <= set("WLT")
                assert row["outcomes"].count("W") == row["port"]
                assert row["scalar_check_max_abs"] < 1e-5
        for size, score in agent["scores"].items():
            subset = {k:v for k, v in levels.items() if size == "all" or k.startswith(size+"/")}
            assert summarize(subset, score["readme"], score["checkpoint_card"], "port" in score) == score
