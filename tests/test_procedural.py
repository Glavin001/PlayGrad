import json

import pytest

from playgrad.levels import Level, rollout
from playgrad.physics import LEVEL, load
from playgrad.procedural import Curriculum, learnability, mutate, noop, sample


def test_sfl_selection_refresh_and_replay():
    def run():
        sampler = Curriculum(21, candidates=4, keep=2, refresh=2)
        for _ in range(3):
            sampler.draw(6, lambda seeds: [(0, 4), (2, 4), (4, 4), (1, 4)])
        return sampler.log

    first, reuse, second = run()
    assert [first, reuse, second] == json.loads(json.dumps(run()))
    assert first["buffer"] == [first["candidates"][i]["seed"] for i in (3, 1)]
    assert first["buffer"] == reuse["buffer"] != second["buffer"]
    assert not reuse["refreshed"] and second["refreshed"]
    assert [r["replay_probability"] for r in first["candidates"]] == [0., .5, 0., .5]
    assert first["replay_fraction"] == .5
    assert set(first["seeds"][3:]) <= set(first["buffer"])
    assert learnability(2, 4)["learnability"] == .2
    assert learnability(0, 0)["learnability"] == 0.
    assert learnability(1, 2, False)["learnability"] == .25
    assert Curriculum(6).draw(4) == Curriculum(6).draw(4)
    with pytest.raises(ValueError):
        learnability(2, 1)


def test_dummy_live_generator_and_filter():
    log = {}
    scene, = sample("empty", seed=3, filter_steps=2, log=log)
    assert len(log["candidates"]) == 2
    assert all(row["initial_probability"] == .5 for row in log["candidates"])
    assert not Level("dummy", scene=scene).moving
    assert rollout(Level("dummy", scene=scene), [.5]*6)["max_displacement"] == 0.


def test_list_padding_keeps_binding_and_pose():
    scene, = sample("list", levels=[LEVEL], size="l")
    h4 = Level(LEVEL)
    padded = Level("padded", scene=scene)
    assert padded.fixed["num_polygons"] == 12
    assert padded.reset()["q"] == h4.reset()["q"]
    assert padded.thrusters[0]["object_index"] == 4
    for action in ([0.]*6, [0., 0., 0., 0., .7, 0.]):
        assert padded.step(padded.reset(), action)["q"] == h4.step(h4.reset(), action)["q"]


def test_live_mutation_uses_input_and_does_not_modify_it():
    source = load()
    altered = mutate(source, "remove_thruster", "gravity", seed=37)
    assert not Level("altered", scene=altered).thrusters
    assert source == load()
    assert len(Level(LEVEL).thrusters) == 1


def test_filter_downweights_already_solved():
    scene = load()
    goal = scene["env_state"]["circle"][1]
    goal["position"] = list(scene["env_state"]["polygon"][4]["position"])
    assert noop(scene, 1)["weight"] == .001
    assert noop(load(), 1)["weight"] == 1.


def test_permutation_updates_slot_references_and_keeps_identity():
    original = load()["env_state"]
    scene, = sample("list", levels=[LEVEL], size="l", mutations=["permute"], seed=11)
    s = scene["env_state"]
    shapes = s["polygon"] + s["circle"]
    thruster, = [t for t in s["thruster"] if t["active"]]
    target = shapes[thruster["object_index"]]
    assert target["canonical_id"] == "polygon/4"
    assert target["position"] == original["polygon"][4]["position"]
    goal, = [b for b in shapes if b["active"] and b["role"] == 2]
    assert goal["canonical_id"] == "circle/1"
    assert goal["id"] >= 12 and goal["position"] == original["circle"][1]["position"]
