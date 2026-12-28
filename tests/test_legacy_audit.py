"""Read-only legacy provenance and settings reconstruction checks."""

import csv
import json

from scripts import legacy_audit as audit


def test_rebuild_from_historical_sources(tmp_path):
    result = audit.generate(tmp_path)
    assert result["config_count"] == 49
    assert result["training_config_count"] == 48
    assert result["reservation_count"] == 44
    assert result["run_counts"]["kinetix_native"] == 35
    for path in tmp_path.iterdir():
        assert path.read_bytes() == (audit.OUT / path.name).read_bytes(), path.name


def test_budget_and_objective_reconstruction():
    inventory = json.loads((audit.OUT / "archive.json").read_text())
    lineage = json.loads((audit.OUT / "sources.json").read_text())
    assert lineage["reservation_files_verified"] == 236
    runs = inventory["runs"]
    short = runs["h4-nablapo-001"]
    assert short["budget_stages"] == [32, 64]
    assert short["decisions"] == 8192 and short["objective"] == "alignment proxy"
    assert "cross" in lineage["rewards"][short["reward_source"]]["source"]
    motor = runs["family-wheel-001"]
    assert "closing" in lineage["rewards"][motor["reward_source"]]["source"]
    current = runs["native-wheel-001"]
    assert current["reward_scale"] == 0.1 and not current["resumed"]
    assert "state.scene.reward" in lineage["rewards"][current["inherited_reward_source"]]["source"]
    assert runs["h4-control-004"]["reuses"] == "h4-control-003"
    assert "decisions" not in runs["h4-control-004"]
    assert (
        runs["h4-control-002"]["actor"] == "ema"
        and runs["h4-control-002"]["last_log"]["update"] == 28
    )
    assert (
        runs["aim"]["decisions"] == 16_384
        and runs["thrust"]["objective"] == "single-step surrogate"
    )
    native = runs["native-nablapo-001"]
    assert (native["network"]["hidden"], native["actor"], native["decisions"]) == (
        [32, 32],
        "live",
        65536,
    )
    assert native["rate"] == 0.003 and runs["dense-lr-93"]["rate"] == 0.0006
    assert [
        runs[f"native-{method}-001"]["actor_steps_per_update"]
        for method in ("nablapo", "shac", "ppo")
    ] == [4, 1, 16]
    for tag in ("original-ppo", "original-ppo-dense"):
        assert runs[tag]["decisions"] == 65_536 and runs[tag]["reward_scale"] == 0.2
        assert runs[tag]["actor_steps_per_update"] == 32


def test_each_delta_links_to_archived_key_and_value():
    runs = json.loads((audit.OUT / "archive.json").read_text())["runs"]
    counts = dict.fromkeys(runs, 0)
    with (audit.OUT / "differences.tsv").open() as file:
        for row in csv.DictReader(file, delimiter="\t"):
            for ref in row["run:config_line"].split(", "):
                tag, line = ref.split(":")
                src = (audit.ROOT / runs[tag]["path"] / "config.json").read_text()
                key = row["key"]
                assert f'"{key}":' in src.splitlines()[int(line) - 1]
                d = json.loads(src)
                vals = {**d.get("values", d), **d.get("ppo", {})}
                assert json.loads(row["recorded_json"]) == vals[key]
                if row["learner"] != "direct vs tracking":
                    counts[tag] += 1
    assert counts == {name: run["changed_or_local"] for name, run in runs.items()}


def test_source_index_distinguishes_default_and_override():
    rows = list(
        audit.source_index(
            "a.py", 'def train(x=256):\n    return ["learner.targets.lr=0.0006",f"run.updates={x}"]'
        )
    )
    assert (1, "default", "train.x", "256") in rows
    assert (2, "override", "learner.targets.lr", "0.0006") in rows
    assert (2, "override", "run.updates", "(runtime)") in rows
