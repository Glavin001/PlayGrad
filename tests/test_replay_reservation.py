import pytest
from scripts.modal_run import reserve, write, verified_inputs


def test_replay_after_training_requires_distinct_check(tmp_path):
    def plan(label):
        return dict(jobs=[dict(check=label,task="s/h4_thrust_aim")])
    trained = reserve(tmp_path, "trained", plan("bench-transfer"), 3)
    with pytest.raises(RuntimeError, match="Unresolved"):
        reserve(tmp_path, "early", plan("boundary-replay"), 3)
    write(trained/"receipt.json", dict(status="completed"))
    reserve(tmp_path, "comparison", plan("boundary-replay"), 3)
    with pytest.raises(RuntimeError, match="Duplicate"):
        reserve(tmp_path, "repeat", plan("boundary-replay"), 3)
    with pytest.raises(RuntimeError, match="Duplicate"):
        reserve(tmp_path, "repeat-train", plan("bench-transfer"), 3)
    write(tmp_path/"official.json", dict(libraries={}))
    with pytest.raises(ValueError, match="library mismatch"):
        verified_inputs(tmp_path, tmp_path, dict(check="boundary-replay"))
