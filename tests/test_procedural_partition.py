from copy import deepcopy

import pytest

from playgrad.physics import load
from playgrad.procedural.partition import Ownership, SPLITS, STREAMS, fingerprint, seed_for


def test_partition():
    prefixes = {seed_for(size, split, 0, stream) >> 24
                for size in "sml" for split in SPLITS for stream in STREAMS}
    assert len(prefixes) == 3 * len(SPLITS) * len(STREAMS)
    assert 0 not in prefixes
    assert seed_for("s", "blind", 2**24 - 1) < 2**32
    with pytest.raises(ValueError):
        seed_for("s", "dev", 2**24)


def test_physical_duplicates_include_permutations():
    scene = load("s/h2_one_wheel_car")
    other = deepcopy(scene)
    state = other["env_state"]
    state["circle"].reverse()
    offset = len(state["polygon"])
    swap = {offset: offset + 1, offset + 1: offset}
    for row in state["circle"]:
        row["id"] = swap[row["id"]]
    for kind, keys in [("joint", ("a_index", "b_index")), ("thruster", ("object_index",))]:
        for row in state[kind]:
            for key in keys:
                row[key] = swap.get(row[key], row[key])
    seen = Ownership()
    assert seen.check("s", "dev", 1, scene) == seen.check("s", "train", 8, other)
    assert [x["field"] for x in seen.collisions] == ["scene"]
    joint = next(x for x in state["joint"] if x["active"])
    joint["motor_binding"] = (joint["motor_binding"] + 1) % 4
    assert fingerprint(scene) != seen.check("s", "train", 8, other)
    assert [x["field"] for x in seen.collisions] == ["scene", "seed"]


def test_shift_and_control_changes():
    scene = load()
    other = deepcopy(scene)
    other["env_state"]["circle"][1]["position"][0] += .005
    assert fingerprint(scene) != fingerprint(other)
    other = deepcopy(scene)
    other["env_state"]["thruster"][0]["power"] *= 2
    assert fingerprint(scene) != fingerprint(other)


def test_distribution_distances_cover_ties_and_category_changes():
    from playgrad.procedural.coverage import compare, describe, raw

    scene = load()
    before = raw(scene)
    scene["env_state"]["polygon"][0]["canonical_id"] = "wall/0"
    assert before == raw(scene)
    r = describe(scene)
    assert describe(load("s/h2_one_wheel_car"))["graph"] == "1,1"
    assert r["bindings"] == "4" and r["graph"] == "none"
    assert not r["degenerate"]
    assert compare([r], [r, r])["passed"]
    diff = compare([r, r], [r, dict(r, bindings="none", goal_distance=100)])
    assert not diff["passed"]
    assert diff["features"]["goal_distance"]["ks"] == .5
    assert diff["features"]["bindings"]["tv"] == .5


def test_partitioned_sfl_never_samples_eval_keys():
    from playgrad.procedural import Curriculum

    sampler = Curriculum(17, candidates=32, keep=4, train_size="l")
    sampler.draw(8, lambda seeds: [(1, 5)] * len(seeds))
    row = sampler.log[0]
    assert row["split"] == "train" and row["fresh_seed_probability"] == 2**-24
    assert all(seed_for("l", "train", 0) <= seed <= seed_for("l", "train", 2**24 - 1)
               for seed in row["seeds"] + [c["seed"] for c in row["candidates"]])


def test_padded_permuted_list_preserves_physical_identity():
    from playgrad.procedural import sample

    ids = ["s/h4_thrust_aim.permute9", "m/h2_car_right", "l/h6_lorry"]
    log = {}
    draws = sample("list", levels=ids, count=16, log=log)
    assert {row["source"] for row in log["candidates"]} == {0, 1, 2}
    for row, scene in zip(log["candidates"], draws, strict=True):
        assert scene["static_env_params"]["num_polygons"] == 12
        source = load(ids[row["source"]].split(".")[0])
        assert fingerprint(scene) == fingerprint(source)


def test_online_session_reuses_worker_and_replays_after_failed_request():
    from playgrad.procedural.session import Session

    session = Session()
    with pytest.raises(RuntimeError):
        session.sample("empty")
    with session:
        pid = session.process.pid
        first = session.sample("list", levels=["s/h4_thrust_aim"], mutations=["gravity"], seed=9)
        with pytest.raises(RuntimeError, match="too small"):
            session.sample("list", levels=["l/h6_lorry"], size="s")
        repeated = session.sample("list", levels=["s/h4_thrust_aim"], mutations=["gravity"], seed=9)
        assert first == repeated and session.process.pid == pid
    assert session.process is None
