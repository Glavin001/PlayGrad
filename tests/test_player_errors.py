"""Replay serialized failures in the actual Player-1 Python client environment."""

import json
import subprocess

import pytest

from playgrad.files import read, sha
from playgrad.player_errors import command_error, encode_error, gym_error
from scripts.player_error_bridge import rejected
from scripts.player_inputs import ROOT


@pytest.mark.parametrize("filename", ["playwright.json", "playwright-current.json"])
def test_client_boundary_replays_actual_playwright_class(filename):
    report = read(ROOT/"boundaries"/filename)
    cases = rejected()
    assert report["boundary_trace_sha256"] == sha(ROOT/"boundaries/trace.json.gz")
    assert report["core_differences"] == len(cases) == 6 and report["client_differences"] == 0
    for case, row in zip(cases, report["comparisons"], strict=True):
        if filename == "playwright.json":
            case["record"]["message"] = case["record"]["message"].replace("-1000, 1000", "-1000,1000")
        assert case == {k: row[k] for k in case}
        assert row["identical_type"] and row["same_headline"]
    subprocess.run([".venv-player/bin/python", "-c", """
import json, sys
from playwright.async_api import Error
from playgrad.player_errors import gym_error

for case in json.load(sys.stdin):
    try:
        raise gym_error(case["record"])
    except Error as exc:
        assert type(exc) is Error
        assert type(exc).__module__ == case["binding"]
        assert exc.message == case["original_headline"]
        assert exc.stack is None
"""], input=json.dumps(report["comparisons"]), text=True, check=True, timeout=15)


@pytest.mark.parametrize("exc", [
    RuntimeError("relative pointer delta must be in [-1000,1000]"),
    RuntimeError("relative pointer delta must be in [-1000, 1000]"),
    RuntimeError("absolute mouse action requires finite x/y in [0, 1000]"),
    ValueError("bad duration"),
])
def test_other_failures_preserve_type_and_message_even_with_same_text(exc):
    restored = gym_error(json.loads(json.dumps(encode_error(exc))))
    assert type(restored) is type(exc) and restored.args == exc.args


def test_reject_unknown_error_records():
    with pytest.raises(TypeError):
        encode_error(Exception("not a command failure"))
    with pytest.raises(ValueError):
        gym_error({"kind": "RuntimeError", "code": "unsupported", "message": "failure"})


@pytest.mark.parametrize("code", ["action_type", "action_id", "duration_ms", "absolute_pointer_range", "reset_required"])
def test_rejection_codes_survive_roundtrip_without_playwright(code):
    record = encode_error(command_error(code))
    assert encode_error(gym_error(json.loads(json.dumps(record)))) == record
    for changed in ({"message": "unrelated error"}, {"kind": "Error"}):
        with pytest.raises(ValueError, match="Inconsistent"):
            gym_error({**record, **changed})
