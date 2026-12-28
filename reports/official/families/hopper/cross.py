"""Check the device receipt, compare matched prefixes and replay each new proposal in Jax2D."""
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

from playgrad.files import read, sha, write
from pulses import KEY, LEVEL, start

HERE = Path(__file__).resolve().parent
DEVICE = Path("reports/modal/hopper-replay-001")
CPU = HERE/"cpu"


def check_receipt():
    receipt = read(DEVICE/"receipt.json")
    plan = read(DEVICE/"reservation.json")["plan"]
    spec = plan["official"]
    assert receipt["status"] == "completed" and receipt["gpu"] == "L4"
    assert receipt["returncode"] == 0 and not receipt["protocol_violation"]
    assert receipt["seconds"] < 600 and read(DEVICE/"terminal.json")["elapsed_seconds"] <= 240
    pre = read(CPU/"preflight.json")
    assert pre["cpu"] == read(CPU/"evaluation.json") and pre["status"] == "completed"
    assert sha(CPU/"preflight.json") == plan["files"]["preflight.json"]
    assert pre["inputs"] == {k:v for k,v in plan["files"].items() if k != "preflight.json"}
    assert spec["task"] == LEVEL and spec["check"] == "hopper-replay" and spec["version"] == "1.0.5"
    assert spec["witness"] == sha(HERE/"witness.npz") == plan["files"]["witness.npz"]
    assert spec["original"] == sha(HERE/"original.json")
    assert sha(HERE/"device.py") == plan["files"]["scripts/gpu_worker.py"]
    assert sha(HERE/"search.py") == plan["files"]["scripts/search.py"]
    assert read(DEVICE/"cache.json") == {spec["library"]: spec["sha256"]}
    assert spec["source"] == "transfer-hopper-001"
    prior = Path("reports/modal") / spec["source"]
    assert spec["receipt"] == sha(prior/"receipt.json")
    assert read(DEVICE/"cache.json") == read(prior/"cache.json")
    assert {"fixed.npz", "evaluation.json", "fixed.json", "terminal.json"} <= receipt["hashes"].keys()
    for path, stamp in receipt["hashes"].items():
        assert sha(DEVICE/path) == stamp
    data = read(DEVICE/"evaluation.json")
    assert not data["training"] and data["runtime"]["key"] == spec["key"]
    assert data["runtime"]["device"] == "NVIDIA L4"
    if data["search"] and data["search"]["replay"]:
        assert {"proposed.npz","candidate.npz"} <= receipt["hashes"].keys()
    assert data["diagnostics"]["bwd_calls"] == 0 and data["diagnostics"]["fwd_calls"] > 0
    return receipt


def candidate(state, env, params, commands):
    q = []
    score = 0.
    for i, action in enumerate(commands, 1):
        _, state, reward, done, info = env.step(KEY, state, jnp.asarray(action), params)
        assert int(state.timestep) == i
        score += float(reward)
        p = state.polygon
        q.append(np.column_stack((p.position[4:8], p.rotation[4:8])).reshape(-1))
        if done:
            break
    event = ("goal" if info["GoalR"] else "hazard" if done and i < 256
             else "timeout" if done else "prefix")
    assert np.isfinite(q).all()
    return dict(steps=i, event=event, score=score, terminal=bool(done), GoalR=bool(info["GoalR"])), np.array(q)


def compare(x, y):
    delta = np.linalg.norm(x[:len(y),:2] - y[:len(x),:2], axis=1)
    return dict(common=len(delta), max_torso_xy_error=float(delta.max()),
                torso_xy_error={str(i):float(delta[i-1]) for i in (1,4,8,16,32,64,len(delta)) if i<=len(delta)})


def main(out):
    receipt = check_receipt()
    result = {"receipt_sha256":sha(DEVICE/"receipt.json"), "source_sha256":sha(__file__)}
    reset = start()
    for name, root in (("cpu", CPU), ("device", DEVICE)):
        data = read(root/"evaluation.json")
        fixed = data["fixed"]
        assert fixed["trace"] == sha(root/"fixed.npz")
        with np.load(root/"fixed.npz") as actual, np.load(HERE/"witness.npz") as ref:
            n = fixed["steps"]
            np.testing.assert_array_equal(actual["actions"], ref["actions"][:n])
            assert len(actual["q"]) == n + 1
            assert np.all(actual["events"][:-1] == 0)
            assert actual["events"][-1] == -1 and fixed["event"] == "hazard"
            np.testing.assert_allclose(actual["rewards"].sum(), fixed["score"], atol=1e-6, rtol=0)
            delta = compare(ref["q"][1:], actual["q"][1:])
            assert delta["max_torso_xy_error"] == fixed["max_torso_xy_error"]
            assert delta["torso_xy_error"] == fixed["torso_xy_error"]
        result[name] = {"fixed":fixed}
        scan = data["search"]
        if not scan or not scan["replay"]:
            continue
        assert scan["proposed_sha256"] == sha(root/"proposed.npz")
        assert scan["replay"]["trace"] == sha(root/"candidate.npz")
        with np.load(root/"proposed.npz") as candidate_data, np.load(root/"candidate.npz") as actual:
            commands = candidate_data["actions"]
            assert commands.shape == (scan["proposed_length"],6) and len(commands) <= 256
            np.testing.assert_array_equal(actual["actions"], commands[:len(actual["actions"])])
            assert scan["verified"] and scan["replay"]["event"] == "goal"
            assert actual["events"][-1] == 1 and not actual["events"][:-1].any()
            assert len(actual["events"]) == scan["replay"]["steps"] == len(commands)
            np.testing.assert_allclose(actual["rewards"].sum(), scan["replay"]["score"], atol=1e-6, rtol=0)
            assert np.isin(commands, (-1,0,1)).all() and not commands[:,3:].any()
            row, poses = candidate(*reset, commands)
            result[name]["searched"] = dict(own_replay=scan["replay"], original=row,
                                             proposal=scan["proposed_sha256"], **compare(poses, actual["q"][1:]))
    write(out, result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
