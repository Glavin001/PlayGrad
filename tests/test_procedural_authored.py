"""Roundtrip authored Kinetix JSON without importing the original simulator."""

import json

import pytest

from playgrad.files import read
from playgrad.levels import Level
from playgrad.procedural import authored as io
from playgrad.procedural.linkage import trace
from playgrad.procedural.partition import digest, fingerprint
from scripts.procedural_authored import ARM, CHAIN, H4, ROOT, local_check

LINKAGE = "reports/procedural-linkage.json"
REPORT = "reports/procedural-authored.json"


def source(name):
    return ROOT / (name + ".json")


def test_inventory_roundtrip(tmp_path):
    rows = local_check(tmp_path)
    assert len(rows) == 74
    assert rows == read(REPORT)["levels"]
    assert rows["s/h8_unicycle_balance"]["inactive_invalid_binding"] == ["thruster/0"]


def test_numeric_key_order_and_passthrough(tmp_path):
    original = read(source(CHAIN))
    matrix = original["env_state"]["collision_matrix"]
    matrix["10"]["11"] = True
    matrix["2"]["11"] = False
    path = tmp_path / "unordered.json"
    path.write_text(json.dumps(original, sort_keys=True))
    loaded = io.load(path)
    assert loaded["env_state"]["collision_matrix"][10][11]
    assert not loaded["env_state"]["collision_matrix"][2][11]
    assert io.prepare(io.to_native(loaded)) == loaded
    for broken in ('{"x":1,"x":2}', '{"0":1,"2":4}'):
        path.write_text(broken)
        with pytest.raises(ValueError):
            io.load(path)


def test_canonical_permutation_preserves_all_edges_and_masks():
    old = io.load(source(CHAIN))
    ordering = {kind: [r["canonical_id"] for r in reversed(old["env_state"][kind])] for kind in io.KINDS}
    ordering["polygon"] = ordering["polygon"][-1:-5:-1] + ordering["polygon"][:-4]
    new = io.edit(old, order=ordering)
    assert old != new and io.graph(old) == io.graph(new)
    assert fingerprint(old) == fingerprint(new)
    assert io.prepare(io.to_native(new)) == new

    def pairs(scene):
        s = scene["env_state"]
        bodies = s["polygon"] + s["circle"]
        return {
            (a["canonical_id"], b["canonical_id"])
            for a in bodies
            for b in bodies
            if s["collision_matrix"][a["id"]][b["id"]]
        }

    assert pairs(old) == pairs(new)
    assert old == io.load(source(CHAIN))


def test_rewire_and_dormant_bindings():
    scene = io.load(source(ARM))
    old = io.graph(scene)
    changed = io.edit(
        scene,
        {"joint/0": {"b_index": "polygon/5", "motor_auto": True}, "polygon/5": {"highlighted": True}},
    )
    assert io.graph(changed)["joint/0"]["b_index"] == "polygon/5"
    assert old["joint/0"]["b_index"] != "polygon/5"
    assert changed["env_state"]["collision_matrix"][4][6]
    assert not changed["env_state"]["collision_matrix"][4][5]
    assert io.prepare(io.to_native(changed)) == changed
    unicycle = io.load(source("s/h8_unicycle_balance"))
    with pytest.raises(ValueError, match="Invalid thruster slot"):
        io.edit(unicycle, {"thruster/0": {"active": True}})
    with pytest.raises(ValueError, match="Unknown body"):
        io.edit(scene, {"joint/0": {"b_index": "missing"}})


def test_bundle_preserves_source_and_edited_model(tmp_path):
    path = source(H4)
    root = tmp_path / "bundle"
    original = io.load(path)
    altered = io.edit(original, {"thruster/0": {"power": 0.125}})
    io.bundle(root, path, altered)
    assert (root / "source.json").read_bytes() == path.read_bytes()
    restored = io.restore(root)
    assert restored == altered

    def push(scene):
        model = Level("test", scene=scene)
        return model.step(model.reset(), [0.0, 0.0, 0.0, 0.0, 1.0, 0.0])["v"]

    assert push(restored) == push(altered) != push(original)
    with pytest.raises(FileExistsError):
        io.bundle(root, path)
    (root / "native.json").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="digest"):
        io.restore(root)


def test_validation():
    scene = io.load(source(H4))
    with pytest.raises(ValueError, match="Unsupported"):
        io.prepare(dict(scene, version=2))
    with pytest.raises(ValueError, match="Wall"):
        io.edit(scene, order={"polygon": [f"polygon/{i}" for i in reversed(range(5))]})
    with pytest.raises(ValueError, match="inactive body"):
        io.edit(scene, {"polygon/4": {"active": False}})
    scene["env_state"]["acc_rr_manifolds"][0]["active"] = True
    with pytest.raises(ValueError, match="warm-started"):
        io.edit(scene, order={"circle": ["circle/1", "circle/0"]})
    scene["env_state"]["thruster"][0]["canonical_id"] = "polygon/4"
    with pytest.raises(ValueError, match="Duplicate"):
        io.prepare(scene)


def test_distinct_authored_level_and_upstream_preservation():
    scene = io.load(LINKAGE)
    checks = read(REPORT)["isolated_kinetix"]
    linkage = checks["linkage"]
    assert digest(io.graph(scene)) == linkage["graph"]
    assert linkage["unique"]
    assert all(x["upstream_reload_equal"] for x in checks.values())
    assert not checks["permuted-chain"]["same_ids"]
    for case in ("thrust", "shared-motors", "permuted-chain", "linkage"):
        assert not checks[case]["loader_differences"] and checks[case]["same_model_reset_step"]
    overrides = checks["loader-overrides"]
    assert not overrides["same_model_reset_step"]
    assert len(overrides["loader_differences"]) == 9
    for direction, expected in ((0.75, 1), (-0.75, 0), (0.0, 0)):
        result = trace(scene, direction)
        original = linkage["original"][str(direction)]
        assert result["event"] == original["event"] == expected
        assert result["steps"] == original["steps"]
        assert result["score"] == pytest.approx(original["score"], abs=0.001)
        assert result["max_anchor_error"] < 0.003
        assert {(13, 14), (14, 15)} <= set(result["contacts"])


def test_exported_layout_in_real_mutation_pipeline(tmp_path):
    from playgrad.procedural import mutate

    src = io.load(LINKAGE)
    permuted = mutate(src, "permute", seed=99)
    assert io.graph(permuted) == io.graph(src)
    assert permuted["env_state"]["circle"] != src["env_state"]["circle"]
    io.save(tmp_path / "saved.json", permuted)
    exported = io.load(tmp_path / "saved.json")
    assert io.graph(exported) == io.graph(src)
    assert trace(exported, 0.75)["event"] == 1


def test_cli_import_edit(tmp_path, monkeypatch):
    patch = tmp_path / "edits.json"
    patch.write_text(json.dumps({"changes": {"thruster/0": {"power": 0.375}}}))
    dest = tmp_path / "play"
    monkeypatch.setattr("sys.argv", ["authored", str(source(H4)), str(dest), "--patch", str(patch)])
    io.main()
    assert io.graph(io.restore(dest))["thruster/0"]["power"] == 0.375
