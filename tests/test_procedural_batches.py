"""Exercise the portable batch reset API in its isolated CPU worker."""

import copy

import jax
import numpy as np
import pytest

from playgrad.physics import load
from playgrad.procedural import sample
from playgrad.procedural.authored import graph, prepare, to_native
from playgrad.procedural.partition import fingerprint
from playgrad.procedural.session import Session


def test_root_batch_rngs_and_old_explicit_seed_contract():
    seed = 2**32 - 1
    key = jax.random.PRNGKey(seed)
    log = {}
    with Session() as session:
        session.sample("dummy", seed=seed, count=3, split_root=True, log=log)
        expected = jax.random.split(jax.random.split(key)[1], 3).tolist()
        assert (
            log["level_rngs"] == expected == [row["key"] for row in log["candidates"]]
        )
        session.sample("dummy", seeds=[7, 13, 128], log=log)
        assert log["level_rngs"] == [[0, 7], [0, 13], [0, 128]]
        session.sample("dummy", seed=seed, count=3, filter_steps=1, ratio=2, log=log)
    root, proposals = jax.random.split(key)
    root, resets = jax.random.split(root)
    root, _ = jax.random.split(root)
    _, choice = jax.random.split(root)
    assert log["choice_key"] == choice.tolist()
    assert [r["key"] for r in log["candidates"]] == jax.random.split(
        proposals, 6
    ).tolist()
    selected = log["selected"]
    assert len(set(selected)) == 3
    assert log["level_rngs"] == np.array(jax.random.split(resets, 6))[selected].tolist()
    with pytest.raises(ValueError):
        sample("dummy", seeds=[5], split_root=True)


def test_numeric_json_ids_survive_padding_and_permutation():
    source = prepare(load("s/h2_one_wheel_car"))
    # Literal labels are valid before padding, but new slots would reuse them.
    data = source["env_state"]
    data["polygon"][4]["canonical_id"] = "circle/2"
    data["circle"][1]["canonical_id"] = "circle/2#1"
    data["joint"][0]["motor_auto"] = True
    exported = to_native(source)
    untouched = copy.deepcopy(exported)
    with Session() as session:
        (first,) = session.sample(
            "list", levels=[exported], size="l", mutations=["permute"], seed=7
        )
        (second,) = session.sample(
            "list", levels=[source], size="l", mutations=["permute"], seed=7
        )
    assert exported == untouched and first == second
    assert fingerprint(first) == fingerprint(source)
    nodes = graph(first)
    assert not nodes["circle/2#2"]["active"]
    assert nodes["circle/2"]["kind"] == "polygon"
    assert nodes["joint/0"]["motor_auto"]
    for name, item in graph(source).items():
        if item["active"]:
            assert nodes[name] == item


def test_pinned_batch_reference_and_positive_control():
    from playgrad.files import read, sha

    report = read("reports/procedural-batches.json")
    assert report["source_lock"] == sha("locks/sources.txt")
    assert report["api"] == sha("playgrad/procedural/__init__.py")
    assert report["worker"] == sha("playgrad/procedural/worker.py")
    assert report["count"] == 8 and report["ratio"] == 2
    assert [(row["mode"], row["filter_steps"]) for row in report["cases"]] == [
        ("list", 0),
        ("list", 2),
        ("random", 0),
    ]
    for row in report["cases"]:
        assert row["original"] == row["port"]
        assert len(set(row["selected"])) == 8
        assert len(row["port"]["hashes"]) == len(row["port"]["level_rngs"]) == 8
    filtered = report["cases"][1]
    candidates = filtered["candidates"]
    assert len(candidates) == 16
    assert sorted({row["weight"] for row in candidates}) == [0.001, 1.0]
    for row in candidates:
        assert row["event"] == row["source"]
        assert row["weight"] == (0.001 if row["source"] else 1.0)
    assert len(set(report["cases"][2]["port"]["hashes"])) == 8


def test_whole_scene_stream_survives_worker_update():
    from playgrad.files import read, sha

    baseline = read("reports/procedural-expanded/summary.json")
    check = read("reports/procedural-expanded/reset-compat.json")
    assert (
        baseline["sources"]["playgrad/procedural/worker.py"] == check["archive_worker"]
    )
    assert check["worker"] == sha("playgrad/procedural/worker.py")
    assert check["api"] == sha("playgrad/procedural/__init__.py")
    assert set(check["sizes"]) == set("sml")
    for size, row in check["sizes"].items():
        assert row["sha256"] == baseline["sizes"][size]["scenes"]
        assert row["rows"] == baseline["count"] == 1024
