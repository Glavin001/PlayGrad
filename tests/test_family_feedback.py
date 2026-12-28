"""Frozen deployment never selects on original Kinetix scores."""
import json

import numpy as np
import pytest

from scripts.family_feedback import feedback, select
from scripts.wandb_inventory import DEVICE, RESULTS, _timeline


def test_precommit_selection():
    data = {"results": {str(u): {"actor": "ema", "return": v}
                        for u, v in [(2, 1.), (1, 1.), (3, -1.)]}}
    choice = select(data, [0, 1, 2, 3])
    assert choice["peak"] == 1 and choice["final"] == 3
    for key, value in (("return", np.nan), ("actor", "raw")):
        data["results"]["1"][key] = value
        with pytest.raises(ValueError):
            select(data, [0, 1, 2, 3])
        data["results"]["1"][key] = 1.
    with pytest.raises(ValueError):
        select(data, [0, 1, 3])


def test_independent_closed_loop_and_first_event(monkeypatch):
    from playgrad.levels import Level
    from scripts import transfer_drift
    level = Level("l/h4_cartpole")
    seen = [[], []]

    def predict(actor, observation):
        seen[actor].append(observation)
        return np.full(6, actor, dtype=np.float32)
    monkeypatch.setattr(transfer_drift, "predict", predict)
    advance_calls = []

    def step(actions, live):
        advance_calls.append(live.tolist())
        q, v = [np.tile(np.float32(level.reset()[k]), (2, 1)) for k in ("q", "v")]
        q[1, 0] += 0.5
        events = np.array([1, 0] if len(advance_calls) == 1 else [0, -1])
        return q, v, events, events, events, np.zeros(2)
    first, second = feedback(level, [0, 1], step)
    assert first["events"].tolist() == [1] and second["events"].tolist() == [0, -1]
    assert advance_calls == [[True, True], [False, True]]
    assert [len(s) for s in seen] == [1, 2]
    assert not np.array_equal(*seen[1])
    assert len(second["q"]) == len(second["actions"]) + 1


def test_wandb_feedback_requires_both_digests(tmp_path):
    folder = tmp_path / "run"
    file = folder / "feedback/result.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({"rows": [dict(update=1, actor="a", trace="b", score=1., event="goal")]}))
    files = {file, folder / "bench/ckpt/actor_000001.npz"}
    hashes = {"bench/ckpt/actor_000001.npz":"a", "feedback/000001.npz":"b"}
    assert all(DEVICE.fullmatch("feedback/" + f) for f in ("selection.json", "result.json", "000001.npz"))
    assert not DEVICE.fullmatch("feedback/private.json") and RESULTS.fullmatch("transfer-gap.json")
    rows = _timeline(files, folder, hashes, tmp_path, None, {})
    assert rows[-1]["feedback/event"] == 1 and rows[-1]["feedback/score"] == 1.
    for key in hashes:
        with pytest.raises(ValueError):
            _timeline(files, folder, dict(hashes, **{key:"changed"}), tmp_path, None, {})


def test_peak_and_sustained_evidence_exclude_shared_failure_and_initialization():
    from scripts.family_report import outcomes
    rows = [dict(update=i, engine=a, original=b, gap=0) for i, (a,b) in enumerate([
        ("goal","goal"), ("timeout","timeout"), ("goal","hazard"), ("goal","goal"),
        ("hazard","goal"), ("goal","goal"), ("goal","goal")])]
    result = outcomes(rows)
    assert result["paired"] == {"both":3, "neither":1, "lost":1, "gained":1}
    assert result["first_joint_goal"]["update"] == 3
    assert result["first_joint_goal_through_final"]["update"] == 5
    assert outcomes(rows[:-2])["first_joint_goal_through_final"] is None


def test_partial_selection_never_calls_last_snapshot_final():
    nominal = {"results":{"1220":{"actor":"ema", "return":1.}, "2440":{"actor":"ema", "return":0.}}}
    choice = select(nominal, [0,1220,2440], partial=True)
    assert choice["final"] is None and choice["last_saved"] == 2440 and choice["peak"] == 1220
