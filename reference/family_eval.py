"""Closed-loop original Kinetix evaluation for a saved PlayGrad family learner.

Run scripts/family_original.sh PACKAGE RUN [OUTPUT] inside Linux dev.
A separate Jax2D process owns the native states, including solver history.
It returns current moving-body poses and velocities for the same frozen NumPy
actor used in the port. Control decisions never come from the port trace.
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write


def send(stream, data):
    stream.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()


def native():
    """Pinned Kinetix interpreter. Keep core simulator and learner imports out."""
    import jax
    import jax.numpy as jnp
    from flax import struct
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.env_state import EnvState
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    setup = json.loads(sys.stdin.readline())
    initial, fixed, params = load_from_json_file(setup["level"])
    env = make_kinetix_env(
        ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False
    )
    engine = env.physics_engine
    n = fixed.num_polygons
    pairs = (
        engine.poly_poly_pairs,
        engine.circle_poly_pairs + jnp.array([n, 0]),
        engine.circle_circle_pairs + n,
    )
    catalog = np.concatenate(pairs)
    ids = jnp.array(setup["slots"])
    velocities = jnp.float32(setup["velocity"])
    count = len(velocities)

    # Instrument each original physics substep. The observation-only fields
    # record the union of physical contact pairs and first native hard event.
    @struct.dataclass
    class Observed(EnvState):
        touches: object = None

    original_step = engine.step
    original_reward = env.compute_reward_info

    def observed(s, p, u):
        nxt, manifolds = original_step(s, p, u)
        moving = jnp.concatenate((s.polygon.inverse_mass, s.circle.inverse_mass)) > 0
        marks = []
        for contacts, pair in zip(manifolds, pairs, strict=True):
            i, j = pair[:, 0], pair[:, 1]
            marks.append(contacts.active & s.collision_matrix[i, j] & (moving[i] | moving[j]))
        return nxt.replace(touches=s.touches | jnp.concatenate(marks)), manifolds

    def with_event(s, manifolds):
        r, info = original_reward(s, manifolds)
        return r, {**info, "event": r}

    engine.step = observed
    env.compute_reward_info = with_event

    def apply_velocity(v):
        full = jnp.zeros((n + fixed.num_circles, 3), dtype=v.dtype).at[ids].set(v.reshape(-1, 3))

        def body(b, start, end):
            return b.replace(velocity=full[start:end, :2], angular_velocity=full[start:end, 2])

        s = Observed(**vars(initial), touches=jnp.zeros(len(catalog), bool))
        return s.replace(polygon=body(s.polygon, 0, n), circle=body(s.circle, n, None))

    batch = jax.vmap(apply_velocity)(velocities)
    # Convert any weak scalar fields to arrays with explicit dtypes so the
    # restored host snapshot reuses the same compiled transition.
    batch = jax.tree.map(lambda x: jnp.asarray(x, dtype=x.dtype), batch)

    def step(s, a, active, key):
        current = s.replace(touches=jnp.zeros_like(s.touches))
        _, nxt, reward, done, info = env.step(key, current, a, params)
        frozen = jax.tree.map(lambda x, y: jnp.where(active, x, y), nxt, s)
        return frozen, reward, done, info["event"], info["GoalR"]

    advance = jax.jit(jax.vmap(step, in_axes=(0, 0, 0, None)))

    @jax.jit
    def view(s):
        def fields(b):
            return jnp.concatenate(
                (b.position, b.rotation[..., None], b.velocity, b.angular_velocity[..., None]), -1
            )

        b = jnp.concatenate((fields(s.polygon), fields(s.circle)), 1)[:, ids]
        return b[:, :, :3].reshape(count, -1), b[:, :, 3:].reshape(count, -1)

    def publish(s, **extra):
        q, v = view(s)
        send(sys.__stdout__, dict(q=q.tolist(), v=v.tolist(), **extra))

    publish(
        batch, limit=int(params.max_timesteps), pairs=catalog.tolist(), frame_skip=int(fixed.frame_skip)
    )
    base = batch
    t = -1
    for line in sys.stdin:
        packet = json.loads(line)
        if packet.get("restart", False):
            batch = base
            t = -1
            publish(batch)
            continue
        t += 1
        actions = jnp.float32(packet["actions"])
        live = jnp.array(packet["live"])
        key = jax.random.PRNGKey(t)
        result = advance(batch, actions, live, key)
        restore = None
        if t == 3 or (t < 3 and np.all(np.asarray(result[2]) | ~np.asarray(live))):
            # Copy every native leaf through host memory, including contacts,
            # then re-execute the same command on the restored decision boundary.
            restored = jax.tree.map(lambda x: jnp.asarray(np.array(x, copy=True)), batch)
            replay = advance(restored, actions, live, key)
            checks = [
                np.array_equal(a, b)
                for a, b in zip(jax.tree.leaves(result), jax.tree.leaves(replay), strict=True)
            ]
            if not all(checks):
                raise RuntimeError("Native restored transition mismatch")
            restore = {"before_step": t, "matching_leaves": len(checks), "active_rows": int(live.sum())}
        batch, reward, done, event, goal = result
        if not np.array_equal(np.asarray(event) > 0, goal):
            raise RuntimeError("Goal indicator and native event disagree")
        publish(
            batch,
            reward=reward.tolist(),
            done=done.tolist(),
            event=event.astype(jnp.int32).tolist(),
            contact=(np.asarray(batch.touches).any(axis=1).tolist() if setup.get("dense",False) else [np.flatnonzero(m).tolist() for m in np.asarray(batch.touches)]),
            restore=restore,
        )


@contextlib.contextmanager
def worker():
    env = {**os.environ, "PYTHONPATH": "/work:/work/upstream/Kinetix", "JAX_PLATFORMS": "cpu"}
    with subprocess.Popen(
        [".venv-kinetix/bin/python", str(Path(__file__).resolve()), "--native"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    ) as process:
        try:

            def exchange(data):
                send(process.stdin, data)
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("Original Kinetix worker exited early")
                return json.loads(line)

            yield exchange
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if process.returncode:
            raise RuntimeError(f"Original Kinetix worker returned {process.returncode}")


def summary(rows):
    def stats(subset):
        return {
            "trials": len(subset),
            "successes": sum(r["event"] == 1 for r in subset),
            "hazards": sum(r["event"] == -1 for r in subset),
            "timeouts": sum(r["truncated"] for r in subset),
            "average_score": float(np.mean([r["score"] for r in subset])),
            "contact_steps": sum(bool(c) for row in subset for c in row["contacts"]),
        }

    return {
        "mean_control_effort": float(np.mean([np.sum(np.square(row["actions"])) for row in rows])),
        **stats(rows),
        "canonical": rows[0]["event"],
        "canonical_score": rows[0]["score"],
        "steps": len(rows[0]["actions"]),
        "variants": stats(rows[1:]),
    }


def compare(rows, port):
    if len(rows) != len(port):
        raise ValueError("Different evaluation trial counts")
    for a, b in zip(rows, port, strict=True):
        if not np.allclose(a["v0"], b["v0"], rtol=0, atol=1e-6):
            raise ValueError("Velocity variants differ")
    return {
        "same_event": sum(a["event"] == b["event"] for a, b in zip(rows, port, strict=True)),
        "canonical_event": port[0]["event"],
        "canonical_score": port[0]["score"],
        "mean_score_delta": float(
            np.mean([a["score"] - b["score"] for a, b in zip(rows, port, strict=True)])
        ),
    }


def evaluate(package, run, out):
    from playgrad.families import digest, unpack
    from playgrad.family_task import commands, features, velocities
    from playgrad.inference import load

    level, _, _, info = unpack(package)
    trained = read(run / "training.json")
    if trained["level"] != level.level_id or any(
        trained[k] != info[k] for k in ("scene_sha256", "xml_sha256", "active")
    ):
        raise ValueError("Actor and package differ")
    starts = velocities(level, evaluation=True)
    n = len(starts)
    steps = {"initial": 0, "trained": trained["updates"]}
    if trained.get("uninterrupted"):
        steps.update({f"update-{i}":i for i in trained["checkpoints"] if i not in (0, trained["updates"])})
    actors = {name: load(run, it) for name, it in steps.items()}
    v0 = np.tile(starts, (len(actors), 1))
    rows = [
        {
            "variant": i % n,
            "v0": v.tolist(),
            "actions": [],
            "rewards": [],
            "scores": [],
            "contacts": [],
            "score": 0.0,
            "event": 0,
            "terminated": False,
            "truncated": False,
        }
        for i, v in enumerate(v0)
    ]
    live = np.ones(len(rows), bool)
    result = {
        "level": level.level_id,
        "backend": "kinetix_jax2d",
        "reset_sha256": digest(starts.tolist()),
        "checkpoints": {k: sha(run / f"ckpt/actor_{i:06d}.npz") for k, i in steps.items()},
    }
    with worker() as exchange:
        state = exchange({"level": level.level_id, "velocity": v0.tolist(), "slots": list(level.slots)})
        limit = state["limit"]
        if limit != level.params["max_timesteps"] or state["frame_skip"] != level.fixed["frame_skip"]:
            raise ValueError("Clock mismatch")
        peak = max(
            np.max(abs(np.asarray(state["q"]) - level.reset()["q"])),
            np.max(abs(np.asarray(state["v"]) - v0)),
        )
        if peak > 1e-6:
            raise ValueError("Initial states differ")
        result["reset_max_error"] = float(peak)
        pairs = state["pairs"]
        for tick in range(limit):
            obs = features(level, np.float32(state["q"]), np.float32(state["v"]))
            outputs = np.vstack(
                [actor(x) for actor, x in zip(actors.values(), np.split(obs, len(actors)), strict=True)]
            )
            actions = commands(outputs, info["active"])
            state = exchange({"actions": actions.tolist(), "live": live.tolist()})
            if state["restore"]:
                result["restore"] = state["restore"]
            for i in np.flatnonzero(live):
                r = rows[i]
                r["actions"].append(actions[i].tolist())
                r["rewards"].append(state["reward"][i])
                r["contacts"].append([pairs[k] for k in state["contact"][i]])
                r["score"] += state["reward"][i]
                r["scores"].append(r["score"])
                event = state["event"][i]
                r.update(
                    steps=tick + 1,
                    event=event,
                    terminated=event != 0,
                    truncated=event == 0 and tick + 1 == limit,
                )
                if state["done"][i] != (r["terminated"] or r["truncated"]):
                    raise RuntimeError("Unexpected native episode ending")
                live[i] = not state["done"][i]
            if not live.any():
                break
    if live.any() or "restore" not in result:
        raise RuntimeError("Incomplete native rollout or restore diagnostic")
    for j, label in enumerate(actors):
        group = rows[j * n : (j + 1) * n]
        result[label] = summary(group)
        for backend in ("mujoco_cpu", "nabla_cuda"):
            path = run / f"{backend}-{label}.json"
            if path.exists():
                result[label][backend] = compare(group, read(path))
        out.mkdir(parents=True, exist_ok=True)
        (out / f"original-{label}.json").write_text(
            json.dumps(group, separators=(",", ":"), allow_nan=False) + "\n"
        )
    write(out / "original.json", result)
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--native"]:
        with contextlib.redirect_stdout(sys.stderr):
            native()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("package", type=Path)
        parser.add_argument("run", type=Path)
        parser.add_argument("out", type=Path, nargs="?")
        args = parser.parse_args()
        print(json.dumps(evaluate(args.package, args.run, args.out or args.run), indent=2))
