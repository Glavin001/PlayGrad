import pytest
from playgrad.craft import reset, step
from playgrad.files import read


def click(s, kind, index=0, button="left"):
    return step(s, dict(kind=kind, index=index, button=button))


def test_reference_steps():
    refs = read("fixtures/player.json")["base_2d_ui_crafting"]
    s = reset(42)
    for kind, ref in zip([None, "output", "book_toggle", "book_entry", "output"], refs, strict=True):
        if kind:
            s = click(s, kind)
        env = ref["game"]["environment"]
        request = env["request"]
        assert s["request"] == request["id"]
        assert s["score"] == ref["game"]["score"]
        assert s["reward"] == ref["reward"]
        assert s["ticks"] == ref["metrics"]["step_count"]
        assert s["invalid"] == ref["metrics"]["invalid_actions"]
        assert s["book"] == [x["recipe_id"] for x in env.get("recipe_book", [])]
        for entity in ref["game"]["entities"]:
            if entity["type"] in ("inventory", "craft"):
                slots = s["inventory"] if entity["type"] == "inventory" else s["grid"]
                assert slots[entity["index"]] == entity.get("stack")
    assert s["score"] == 6 and s["completed"] == 1
    picked = click(s, "inventory", 34)
    assert picked["reward"] == 1
    assert click(picked, "equipment", 0)["reason"] == "slot_rejects_item"
    placed = click(picked, "equipment", 2)
    assert placed["reward"] == 2 and placed["completed"] == 2
    assert s["inventory"][34]["item"] == "iron_leggings"


def test_manual_and_rejected_recipes():
    s = click(reset(), "book_toggle")
    rejected = click(s, "book_entry", 2)
    assert rejected["reason"] == "recipe_unavailable" and rejected["inventory"] == s["inventory"]
    for slot, destinations in [(31, (0, 1, 2)), (27, (4, 7))]:
        s = click(s, "inventory", slot)
        for target in destinations:
            s = click(s, "craft", target, "right")
        s = click(s, "inventory", slot)
    assert s["score"] == pytest.approx(3) and s["output"]["item"] == "iron_pickaxe"
    s = click(s, "book_entry")
    assert s["reward"] == 0
    assert click(s, "output")["completed"] == 1


def test_smelt():
    s = next(s for s in map(reset, range(1, 100)) if s["mode"] == "furnace")
    s = click(s, "book_toggle")
    s = click(s, "book_entry", s["book"].index(s["request"]))
    fuel = next(i for i, x in enumerate(s["inventory"]) if x and x["item"] == "coal")
    s = click(click(s, "inventory", fuel), "furnace_fuel")
    assert s["score"] == 3
    for _ in range(4):
        s = click(s, "wait")
    assert s["output"] is None
    s = click(s, "wait")
    assert s["output"]["item"] == s["request"].removeprefix("smelt_")
    assert click(s, "output")["score"] == 6


def test_seeded_books_support_both_grid_sizes():
    samples = {}
    for seed in range(1, 500):
        s = reset(seed)
        if s["grid_size"]:
            samples[s["request"]] = s
    assert len(samples) == 18  # Three selector values trigger a furnace request.
    for s in samples.values():
        s = click(s, "book_toggle")
        s = click(s, "book_entry", s["book"].index(s["request"]))
        assert s["output"]["item"] == s["request"]
        assert click(s, "output")["score"] == pytest.approx(6)


def test_browser_pointer_sequence():
    s = reset(42)
    for ref in read("fixtures/player.json")["base_2d_ui_crafting"]:
        if ref["action"]:
            s = step(s, ref["action"])
        player = ref["game"]["player"]
        assert s["pointer"] == pytest.approx([player["cursor_x"], player["cursor_y"]])
        assert s["reward"] == ref["reward"]
        assert s["request"] == ref["game"]["environment"]["request"]["id"]
        assert s["invalid"] == ref["metrics"]["invalid_actions"]
