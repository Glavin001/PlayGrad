"""Deterministic conformance checks. Keep numerical differences visible in reports."""
import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .files import read, write
from .runtime import AIM, CRAFT, THRUST, reset, step, thrust


def point(a):
    v = x = 0.
    for _ in range(4):
        v += .1*a
        x += .1*v
    return x


def loss(a):
    return (point(a)-.05)**2


def descent(state, end):
    a = state["a"]
    for _ in range(state["update"], end):
        a = float(a - 10*jax.grad(loss)(a))
    return dict(update=end, a=a, loss=loss(a))


def numerical(out):
    results = {}
    for fn, expected in [(point, .1), (loss, -.01)]:
        ad = float(jax.grad(fn)(0.))
        fd = (fn(.001)-fn(-.001))/.002
        np.testing.assert_allclose([ad, fd], expected, atol=1e-4)
        results[fn.__name__] = dict(autodiff=ad, centered=fd)
    assert jax.grad(lambda x: loss(jax.lax.stop_gradient(x)))(0.) == 0.
    start = dict(update=0, a=0.)
    saved = Path(out)/"point.json"
    write(saved, descent(start, 5))
    restored = json.loads(subprocess.check_output([sys.executable, "-m", "playgrad.checks", saved]))
    final = descent(start, 10)
    for key in final:
        np.testing.assert_allclose(restored[key], final[key], rtol=0., atol=1e-6)
    assert final["loss"] < .05*loss(0.)
    return {**results, "checkpoint": restored, "initial_loss": loss(0.)}


def compare_aim(rows):
    state = reset(AIM)
    trace = []
    for row in rows:
        if a := row["action"]:
            state = step(AIM, state, [a["mouse"]["dx"], a["mouse"]["dy"], 1])
        g = row["game"]
        player, target = g["player"], g["entities"][1]
        expected = [player["yaw"], player["pitch"], target["yaw"], target["pitch"], target["distance"]]
        actual = state["view"] + state["target"] + [state["distance"]]
        np.testing.assert_allclose(actual, expected, atol=1e-5)
        np.testing.assert_allclose(state["projection"][:2], [target["screen_x"], target["screen_y"]], atol=.01)
        assert (state["hits"], state["shots"], state["reward"], state["ticks"]) == (
            row["metrics"]["hits"], row["metrics"]["shots"], row["reward"], row["metrics"]["step_count"])
        trace.append(state)
    assert [s["reward"] for s in trace] == [0, 0, 1]
    return trace


def compare_craft(rows):
    state = reset(CRAFT)
    trace = []
    for row, kind in zip(rows, [None, "output", "book_toggle", "book_entry", "output"], strict=True):
        if kind:
            state = step(CRAFT, state, row["action"])
        g = row["game"]
        inv = [e.get("stack") for e in g["entities"] if e["type"] == "inventory"]
        assert state["inventory"] == inv
        assert state["request"] == g["environment"]["request"]["id"]
        assert (state["ticks"], state["score"], state["reward"], state["invalid"]) == (
            row["metrics"]["step_count"], g["score"], row["reward"], row["metrics"]["invalid_actions"])
        trace.append({k: state[k] for k in ["ticks", "request", "inventory", "score", "reward", "invalid"]})
    assert [s["reward"] for s in trace] == [0, 0, 1, 2, 3]
    return trace


def compare_physics():
    results = {}
    for name, case in read("fixtures/thrust.json").items():
        sim = thrust()
        state = sim.reset()
        trace = []
        for i, ref in enumerate(case["steps"]):
            state = sim.step(state, case["action"])
            q, v = (np.reshape(state[k], (3, 3)) for k in ("q", "v"))
            pos = np.linalg.norm(q[:, :2]-ref["position"], axis=1)/np.hypot(5, 5)
            vel = np.linalg.norm(v[:, :2]-ref["velocity"], axis=1)/100
            angle = np.abs((q[:, 2]-ref["rotation"]+np.pi)%(2*np.pi)-np.pi)/np.pi
            omega = np.abs(v[:, 2]-ref["angular_velocity"])/50
            expected = int(ref["success"]) if not ref["done"] or ref["success"] else -1
            trace.append(dict(decision=i+1, position=max(pos), velocity=max(vel), angle=max(angle),
                              angular_velocity=max(omega), contacts=state["contacts"], event=state["event"],
                              reference_event=expected, reward_delta=state["reward"]-ref["reward"]))
            if state["terminated"] or state["truncated"]:
                break
        mismatch = next((r["decision"] for r in trace if r["event"] != r["reference_event"]), None)
        assert mismatch is None and len(trace) == len(case["steps"]), (name, mismatch)
        p95 = {k: float(np.percentile([r[k] for r in trace[:8]], 95))
               for k in ("position", "velocity", "angle", "angular_velocity")}
        assert max(p95.values()) <= .05
        results[name] = dict(early_p95=p95, first_event_mismatch=mismatch, trace=trace,
                             max_position_error=max(r["position"] for r in trace))
    return results


def branch_checks():
    cases, expected = [], []
    for task, first, same, changed in [
        (AIM, [0, 0, 1], [315, -97, 1], [315, -97, 0]),
        (CRAFT, dict(kind="output"), dict(kind="book_toggle"), dict(kind="output")),
        (THRUST, [0.]*6, [0.]*6, [0., 0., 0., 0., 1., 0.]),
    ]:
        parent = step(task, reset(task), first)
        before = json.dumps(parent, sort_keys=True)
        a, b = step(task, parent, same), step(task, parent, changed)
        assert before == json.dumps(parent, sort_keys=True)
        assert a != b and step(task, parent, same) == a
        assert (a["reward"] != b["reward"] if task != THRUST else a["q"][0] > b["q"][0])
        for action, result in [(changed, b), (same, a), (same, a)]:
            cases.append(dict(task=task, state=parent, actions=[action]))
            expected.append([result])
    fresh = subprocess.check_output([sys.executable, "-m", "playgrad.runtime"], input=json.dumps(cases).encode())
    assert json.loads(fresh) == expected
    return cases


if __name__ == "__main__":
    print(json.dumps(descent(read(sys.argv[1]), 10)))
