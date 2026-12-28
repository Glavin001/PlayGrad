"""CPU Episode uses authentic Player-1 binding errors without running a browser."""

import json
import subprocess
import sys
from copy import deepcopy

import pytest

from playgrad.files import read, sha
from playgrad.player_episode import Episode
from playgrad.player_errors import encode_error, gym_error
from reference.player_inputs import cmd, relative
from scripts.player_inputs import ROOT

GAME = "player1/base_2d_arcade_planar"


def test_default_input_panel(tmp_path):
    out = tmp_path / "default.json"
    subprocess.run(
        [sys.executable, "-m", "scripts.player_default", "--out", str(out)],
        check=True,
        timeout=90,
    )
    report = read(out)
    source = read(ROOT / "compatibility.json")
    assert report == read(ROOT / "default.json")
    assert report["original_observations_sha256"] == sha(ROOT / "compatibility.json")
    assert report["playwright"] == source["playwright"] == "1.66.1"
    assert report["trace_sha256"] == source["trace_sha256"]
    assert report["mode"] == "playgrad.player_episode.Episode"
    assert report["errors"] == "auto"
    assert report["accepted"] == report["commands"] == 393
    assert report["invalid_commands"] == len(report["comparisons"]) == 118
    assert report["failed_rows"] == 0
    assert report["validation_differences"] == report["exception_type_differences"] == 0
    assert report["headline_differences"] == report["roundtrip_differences"] == 0
    originals = {(r["trace"], r["index"]): r for r in source["comparisons"]}
    engine = 0
    for row in report["comparisons"]:
        ref = originals.pop((row["trace"], row["index"]))
        assert row["same_type"] and row["same_headline"] and row["roundtrip"]
        assert row["local_unchanged"] and row["game_unchanged"]
        assert row["local_message"] == ref["headline"]
        assert row["local_binding"] == ref["binding"]
        assert row["local_class"] == ref["original_class"]
        if row["record"]["code"] == "relative_pointer_range":
            assert row["local_class"] == "Error"
            engine += 1
    assert not originals and engine == 6


def test_typed_and_compact_deltas():
    from playwright.async_api import Error

    typed = cmd(mouse=relative(-1001, 0))
    compact = {k: v for k, v in typed.items() if k != "type"}
    with pytest.raises(ValueError, match="errors must be"):
        Episode(GAME, errors="unknown")
    for options in ({}, {"errors": "playwright"}, {"errors": "standalone"}):
        env = Episode(GAME, **options)
        env.reset()
        before = deepcopy(env.state)
        for action in (typed, compact):
            sdk = action is typed and options.get("errors") != "standalone"
            with pytest.raises(Error if sdk else RuntimeError) as rejected:
                env.step(action)
            exc = rejected.value
            assert exc.player1_code == "relative_pointer_range"
            assert env.count == 0 and env.state == before
            wire = json.loads(json.dumps(encode_error(exc)))
            assert wire["kind"] == "RuntimeError"
            decoded = gym_error(wire)
            assert type(decoded) is Error and decoded.stack is None
            if sdk:
                assert type(exc) is Error and exc.stack is None
                assert str(decoded) == str(exc)
        assert env.step({})["ticks"] > 0 and env.count == 1
    unrelated = Error(str(decoded))
    with pytest.raises(TypeError):
        encode_error(unrelated)


def test_missing_sdk_and_broken_transitive_dependency():
    # Exercise the lazy fallback without changing either installed venv.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from playgrad.player_episode import Episode
from reference.player_inputs import cmd, relative

class BlockSDK:
    missing = "playwright"
    def find_spec(self, fullname, path, target=None):
        if fullname == "playwright":
            raise ModuleNotFoundError(self.missing, name=self.missing)

assert "playwright" not in sys.modules
guard = BlockSDK()
sys.meta_path.insert(0, guard)
game = "player1/base_2d_arcade_planar"
env = Episode(game)
env.reset()
bad = cmd(mouse=relative(0, 1001))
try:
    env.step(bad)
except RuntimeError as exc:
    assert exc.player1_code == "relative_pointer_range"
else:
    raise AssertionError("Invalid relative motion must fail without an SDK")
try:
    Episode(game, errors="playwright")
except ModuleNotFoundError as exc:
    assert exc.name == "playwright"
else:
    raise AssertionError("An explicit SDK requirement must not be ignored")
guard.missing = "greenlet"
try:
    env.step(bad)
except ModuleNotFoundError as exc:
    assert exc.name == "greenlet"
else:
    raise AssertionError("A broken SDK import must be visible")
assert env.count == 0
""",
        ],
        check=True,
        timeout=30,
    )
