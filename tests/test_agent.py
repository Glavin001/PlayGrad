import pytest

from playgrad import agent, runtime
from playgrad.files import read


@pytest.mark.parametrize("task", [runtime.AIM, runtime.THRUST, runtime.CRAFT])
def test_saved_actor(task):
    s = runtime.reset(task)
    for _ in range(257):
        a = agent.action(task, s)
        if a is None:
            break
        s = runtime.step(task, s, a)
    else:
        pytest.fail("agent did not stop")
    if task == runtime.THRUST:
        assert s["event"] == 1 and s["step"] == 26
    elif task == runtime.CRAFT:
        assert s["completed"] == 1 and s["score"] == 6
    else:
        assert s["hits"] == s["shots"] == 1


def test_reference_replay_evidence():
    aim = read("reports/pilot/aim/original.json")
    kin = read("reports/pilot/thrust/original.json")
    for label in ("initial", "trained"):
        actions = read(f"reports/pilot/aim/{label}-actions.json")
        rows = [r for r in aim if r["actor"] == label]
        assert len(rows) == 16
        for row in rows:
            s = runtime.reset(runtime.AIM, row["seed"])
            x, y = actions[str(row["seed"])]
            assert runtime.step(runtime.AIM, s, [round(x*1000), round(y*1000), 1])["hits"] == row["reward"]
        rows = [r for r in kin if r["actor"] == label]
        local = read(f"reports/pilot/thrust/{label}-actions.json")
        assert len(rows) == len(local) == 33
        assert all(row["success"] == (sim["event"] == 1) for row, sim in zip(rows, local))


def test_reload_learner_checkpoints():
    from scripts.gpu_worker import check_actor
    from pathlib import Path
    for name in ("aim", "thrust"):
        check_actor(Path("reports/pilot")/name, 128)


def test_inspector_replays_closed_loop_policy():
    from playgrad.files import read
    expected = read(agent.PHYSICAL_RUN/"mujoco_cpu-trained.json")[0]
    state = runtime.reset(runtime.THRUST)
    powers = []
    for _ in range(256):
        action = agent.action(runtime.THRUST, state)
        if action is None:
            break
        powers.append(action[4])
        state = runtime.step(runtime.THRUST,state,action)
    assert len(set(powers)) > 1
    assert powers == pytest.approx(expected["actions"],abs=1.e-5)
    assert state["event"] == expected["event"] == 1


def test_inspector_replays_multibody_actor():
    import numpy as np
    from playgrad.viewer import has_pilot
    task = "kinetix/s/h2_one_wheel_car"
    assert has_pilot(task)
    expected = read(agent.family_runs()[task]/"mujoco_cpu-trained.json")[0]
    state = runtime.reset(task)
    for command in expected["actions"]:
        action = agent.action(task, state)
        np.testing.assert_allclose(action, command, atol=2e-5)
        state = runtime.step(task, state, action)
    assert state["event"] == 1
    assert agent.action(task, state) is None


@pytest.mark.parametrize("method", ["nablapo", "shac", "ppo"])
def test_native_final_checkpoint(method):
    from playgrad.files import read
    choice = method+"-256"
    label, folder, step = agent.thrust_choices()[choice]
    assert "native" in label and step == 256
    recorded = read(folder/"mujoco_cpu-trained.json")[0]
    state = runtime.reset(runtime.THRUST)
    for expected in recorded["actions"]:
        command = agent.action(runtime.THRUST,state,choice)
        assert command[4] == pytest.approx(expected,abs=1.e-5)
        state = runtime.step(runtime.THRUST,state,command)
    assert recorded["event"] == state["event"]
    assert state["terminated"] or state["truncated"]
    with pytest.raises(ValueError):
        agent.action(runtime.THRUST,runtime.reset(runtime.THRUST),"../unverified")


def test_shared_player_inspector():
    from playgrad.viewer import policies
    for task in runtime.TASKS:
        if not task.startswith("player1/"):
            continue
        state = runtime.reset(task)
        assert {"player-0","player-4","player-8"} <= policies(task).keys()
        for choice in ("player-0","player-4","player-8"):
            command = agent.action(task, state, choice)
            runtime.step(task, state, command)



def test_single_level_inspector():
    from playgrad.viewer import policies
    for task in (*runtime.LEVELS, runtime.THRUST):
        assert "local-ppo" in policies(task)
        state = runtime.reset(task)
        action = agent.action(task, state, "local-ppo")
        assert len(action)==6
        assert runtime.step(task, state, action)["step"]==1
