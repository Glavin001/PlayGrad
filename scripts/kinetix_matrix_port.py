"""CPU evaluation in small batches. Compare all eight-step prefixes to Level.step before proceeding."""
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np

from playgrad.files import read, write
from playgrad.levels import Level
from scripts.kinetix_matrix_cases import SHORT, short
from scripts.kinetix_matrix_policy import schedules, signature


def batch(level, actions):
    """Reuse isolated MuJoCo data objects and vectorize the port's six binding and clipping functions."""
    n, horizon, _ = actions.shape
    model = level.model
    start = level.reset()
    data = [mj.MjData(model) for _ in range(n)]
    q = np.tile(np.array(start["q"]), (n, 1))
    v = np.tile(np.array(start["v"]), (n, 1))
    steps = np.zeros(n, int)
    events = np.zeros(n, np.int8)
    history = np.zeros((n, horizon, model.nv//3, 6))
    rewards = np.zeros((n, horizon))
    previous = -np.ones(n)
    roles = [level.bodies[i]["role"] for i in level.shape_ids]
    actions = actions.astype(float)
    for t in range(horizon):
        active = np.flatnonzero(events == 0)
        if not len(active):
            break
        steps[active] += 1
        for _ in range(level.fixed["frame_skip"]):
            ctrl = level.controls(q, v, actions[:, t])
            for i in active:
                d = data[i]
                d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i], ctrl[i]
                mj.mj_step(model, d)
                if d.warning.number.any():
                    raise FloatingPointError("MuJoCo warning")
                q[i], v[i] = d.qpos, d.qvel
                if not events[i] and d.ncon:
                    value = 0
                    for c in d.contact:
                        if c.dist > 0:
                            continue
                        product = roles[c.geom[0]]*roles[c.geom[1]]
                        if product == 3:
                            value = -1
                            break
                        if product == 2:
                            value = 1
                    events[i] = value
            q, v = level.clip(q, v)
            current = level.distance(q)
            if _ == 0:
                distance = current
            else:
                distance = np.where(already, distance, current)
            already = events != 0
        _, _, reward, previous = level.outcome(t+1, events, previous, distance)
        rewards[active, t] = reward[active]
        history[active, t, :, :3] = q[active].reshape(len(active), -1, 3)
        history[active, t, :, 3:] = v[active].reshape(len(active), -1, 3)
    if not np.isfinite(history).all() or not np.isfinite(rewards).all():
        raise FloatingPointError("Nonfinite CPU episode")
    return steps, events, history, rewards


def run(name, root, calibration):
    start = time.monotonic()
    dst = root/(name+".json")
    commands = schedules(name)
    stamp = signature(commands)
    trace = dst.with_suffix(".npz")
    if dst.exists() and read(dst).get("actions_sha256") == stamp and trace.exists():
        return
    try:
        level = Level(name)
        # Validate this faster evaluator against all of the short scalar runs.
        steps, events, states, rew = batch(level, short(name)[:SHORT])
        with np.load(calibration/(name+".npz"), allow_pickle=False) as raw:
            valid = raw["valid"][:SHORT]
            gap = float(abs(states[valid]-raw["body"][:SHORT][valid]).max())
            np.testing.assert_array_equal(steps, valid.sum(axis=1))
            np.testing.assert_array_equal(events == 1, raw["success"][:SHORT].any(axis=1))
            np.testing.assert_allclose(rew[valid], raw["reward"][:SHORT][valid], atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(states[valid], raw["body"][:SHORT][valid], atol=1e-5, rtol=1e-5)
        parts = [batch(level, commands[i:i+25]) for i in range(0, len(commands), 25)]
        steps, events, states, rewards = [np.concatenate(v) for v in zip(*parts, strict=True)]
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(trace, xy=states[..., :2].astype(np.float32), reward=rewards.astype(np.float32))
        result = dict(actions_sha256=stamp, steps=steps.tolist(), outcome=events.tolist(),
                      score=rewards.sum(axis=1).tolist(), calibration_max_abs=gap, version=mj.__version__)
    except Exception as exc:
        result = dict(error=repr(exc))
    write(dst.with_suffix(".tmp"), result)
    dst.with_suffix(".tmp").replace(dst)
    print(name, round(time.monotonic()-start, 2), result.get("error", result.get("outcome", []).count(1)), flush=True)


if __name__ == "__main__":
    for name in sys.argv[2:] or read("locks/inventory.json")["kinetix"]:
        run(name, Path(sys.argv[1])/"port", Path("runs/kinetix-matrix/cpu"))
