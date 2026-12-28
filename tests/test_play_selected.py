from pathlib import Path

import numpy as np
import pytest

from playgrad.files import sha, write
from playgrad.inference import load
from scripts.play_selected import export

def test_export_verified_actor_without_learner(tmp_path, monkeypatch):
    from playgrad import agent, runtime
    path=Path("reports/modal/critic-replay-001/task/ckpt/full_000130.npz").resolve()
    row=dict(method="nablapo", seed=92, update=130, wins=32, checkpoint=str(path),
             checkpoint_sha256=sha(path), policy_spec_sha256=sha(path.parent.parent/"policy_spec.json"))
    with pytest.raises(ValueError,match="changed"):
        export(dict(row,checkpoint_sha256="0"*64),tmp_path)
    root=tmp_path/"reports/dense/play"
    result=export(row,root)
    write(root/"actors.json",[result])
    run=root/"nablapo-92"
    with np.load(run/"ckpt/actor_000130.npz",allow_pickle=False) as z:
        assert all(k.startswith("actor/") or k=="__meta__" for k in z)
    start=runtime.reset(runtime.THRUST)
    monkeypatch.chdir(tmp_path)
    agent.thrust_choices.cache_clear()
    agent.thrust_policy.cache_clear()
    try:
        choice="peak-nablapo-92"
        assert "peak 32/32" in agent.thrust_choices()[choice][0]
        q,v=np.array(start["q"]),np.array(start["v"])
        x=np.r_[q[:2]-q[6:8],v[:2]-v[6:8]]
        assert agent.strength(start,choice)==pytest.approx((load(run,130)(x)[0]+1)/2)
    finally:
        agent.thrust_choices.cache_clear()
        agent.thrust_policy.cache_clear()


@pytest.mark.parametrize("task,choice", [
    ("kinetix/m/arm_left","dense-arm-nablapo-92-13"),
    ("kinetix/m/arm_left","dense-arm-ppo-92-17"),
    ("kinetix/s/h2_one_wheel_car","dense-wheel-nablapo-90-10"),
])
def test_restore_peak_motor_policy(task, choice):
    from playgrad import agent, runtime
    assert "peak 32/32" in agent.family_choices()[task][choice][0]
    state = runtime.reset(task)
    for _ in range(256):
        command = agent.action(task,state,choice)
        if command is None:
            break
        state = runtime.step(task,state,command)
    assert state["terminated"] or state["truncated"]
    assert np.isfinite(state["score"])
