"""Batched MJCF + planar candidate, checked against its own scalar replay."""
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mujoco as mj
import numpy as np

from playgrad.files import read, sha, write
from playgrad.planar import PlanarLevel, solve
from scripts import kinetix_matrix_port as port
from scripts import kinetix_matrix_validate as scalar
from scripts import kinetix_matrix_long as audit

ROOT = Path("runs/planar-long")


@jax.jit
def mapped(layout, alive, pose, incoming, free, jc, cc):
    def one(args):
        live, q, v, speed, joint, contact = args
        return jax.lax.cond(live, lambda: solve(layout, q, v, speed, joint, contact),
                            lambda: (q*0., speed, joint, contact, jnp.zeros(len(contact), bool)))
    return jax.lax.map(one, (alive, pose, incoming, free, jc, cc))


def batch(level, actions):
    n, horizon, _ = actions.shape
    model, ids = level.model, level.ids
    start = level.reset()
    data = mj.MjData(model)
    q, v = (np.tile(start[key], (n, 1)) for key in ("q", "v"))
    jc, cc = (np.tile(np.asarray(start[key], np.float32), (n, 1, 1))
              for key in ("joint_impulses", "contact_impulses"))
    pose, incoming = (np.tile(field, (n, 1, 1)) for field in (level.pose, level.speed))
    roles = np.array([b['role'] for b in level.bodies])
    products = roles[level.pairs].prod(axis=-1)
    steps, events = np.zeros(n, int), np.zeros(n, np.int8)
    history = np.zeros((n, horizon, len(ids), 6))
    rewards = np.zeros((n, horizon))
    previous = -np.ones(n)
    for t in range(horizon):
        alive = events == 0
        active = np.flatnonzero(alive)
        if not len(active):
            break
        steps[alive] += 1
        distance = previous.copy()
        for _ in range(level.fixed["frame_skip"]):
            pose[:, ids], incoming[:, ids] = q.reshape(n, -1, 3), v.reshape(n, -1, 3)
            # NumPy rounds mixed float32/double augmented assignments differently
            # for an array of actuators. Match the scalar replay at each tick.
            for i in active:
                data.qpos[:], data.qvel[:], data.ctrl[:] = q[i], v[i], level.controls(q[i], v[i], actions[i, t])
                mj.mj_step(model, data)
                if data.warning.number.any():
                    raise FloatingPointError("MuJoCo warning")
                q[i], v[i] = data.qpos, data.qvel
            free = incoming.copy()
            free[:, ids] = v.reshape(n, -1, 3)
            dq, speed, jc, cc, contacts = map(np.asarray, mapped(
                level.device_layout, alive, pose, incoming, free, jc, cc))
            after = q.astype(np.float32) + dq[:, ids].reshape(n, -1)
            q[:], v[:] = level.clip(after, speed[:, ids].reshape(n, -1))
            event = np.where((contacts & (products == 3)).any(1), -1,
                             (contacts & (products == 2)).any(1))
            distance = np.where(events == 0, level.distance(q), distance)
            events[:] = np.where(events == 0, event, events)
        _, _, reward, previous = level.outcome(t+1, events, previous, distance)
        rewards[alive, t] = reward[alive]
        history[alive, t, :, :3] = q[alive].reshape(len(active), -1, 3)
        history[alive, t, :, 3:] = v[alive].reshape(len(active), -1, 3)
    if not np.isfinite(history).all() or not np.isfinite(rewards).all():
        raise FloatingPointError("Nonfinite CPU episode")
    return steps, events, history, rewards


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT/"original").exists():
        (ROOT/"original").symlink_to("../kinetix-long/original", target_is_directory=True)
    paths = ("playgrad/planar.py", "playgrad/planar_kernels.py", "playgrad/levels.py",
             "scripts/planar_long.py", "scripts/kinetix_matrix_policy.py",
             "scripts/kinetix_matrix_validate.py", "scripts/kinetix_matrix_port.py")
    provenance = {key: sha(key) for key in paths}
    lock = ROOT/"sources.json"
    if lock.exists() and read(lock) != provenance:
        raise ValueError("Use a fresh run directory after source changes")
    write(lock, provenance)
    base = read("reports/kinetix_matrix_long.json")["levels"]
    names = read("locks/inventory.json")["kinetix"]
    checks = read(ROOT/"scalar.json")["levels"] if (ROOT/"scalar.json").exists() else {}
    with patch.object(port, "Level", PlanarLevel), patch.object(port, "batch", batch), \
         patch.object(scalar, "Level", PlanarLevel):
        for name in sorted(names, key=lambda x: base[x]["status"] != "outside_gate"):
            start = monotonic()
            port.run(name, ROOT/"port", Path("runs/planar-matrix/cpu"))
            row = read(ROOT/"port"/(name+".json"))
            if "error" in row:
                raise ValueError(name, row["error"])
            if name not in checks:
                checks[name] = scalar.validate(name, ROOT/"port")
            failed = [key for key, v in checks.items() if not v["terminal_match"] or
                      max(v["position_max_abs"], v["reward_max_abs"]) > 1e-5]
            write(ROOT/"scalar.json", dict(levels=checks, failed=failed))
            result = audit.paired(name, row, read(ROOT/"original"/(name+".json")))
            print(name, result["status"], result["delta"], round(monotonic()-start, 2), failed, flush=True)
    if provenance != {key: sha(key) for key in paths}:
        raise ValueError("Source changed during evaluation")
    with patch.object(audit, "RESULT", ROOT/"complete.json"):
        audit.aggregate(ROOT)
    report = read(ROOT/"complete.json")
    report.update(sources=provenance, backend=PlanarLevel.backend, gpu_verified=False,
                  metric="MuJoCo + planar constraints minus Kinetix binary success rate, 100 scripts per level",
                  originals={name: sha(ROOT/"original"/(name+".json")) for name in names})
    if "minimal_disagreement" in report:
        report["minimal_disagreement"]["order"][1] = PlanarLevel.backend
    write("reports/planar/long.json", report)


if __name__ == "__main__":
    main()
