"""Frozen entity actor in upstream Kinetix. Only seed IDs and controls go to Jax2D."""

import argparse
import gzip
import json
import os
import subprocess
import sys
import time
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from playgrad.files import read, sha, write
from playgrad.procedural.partition import digest, seed_for

MODES = ("idle", "initial", "trained")


def native():
    from importlib.metadata import version

    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.environment.ued import ued

    from playgrad.procedural.worker import pack

    @cache
    def factory(size):
        params = ued.EnvParams()
        fixed = ued.static_env_params_from_size(size)
        sample = ued.make_reset_fn_sample_kinetix_level(params, fixed, ued.UEDParams())
        env = make_kinetix_env(
            ActionType.CONTINUOUS,
            ObservationType.SYMBOLIC_ENTITY,
            None,
            params,
            fixed,
            auto_reset=False,
        )
        original = env.compute_reward_info
        engine = env.physics_engine
        n = fixed.num_polygons
        pairs = jnp.concatenate(
            (
                engine.poly_poly_pairs,
                engine.circle_poly_pairs + jnp.array([n, 0]),
                engine.circle_circle_pairs + n,
            )
        )

        def audit(state, manifolds):
            # Keep the original reward, done and first-event selection unchanged.
            reward, info = original(state, manifolds)
            roles = jnp.concatenate(
                (
                    state.polygon_shape_roles * state.polygon.active,
                    state.circle_shape_roles * state.circle.active,
                )
            )
            i, j = pairs[:, 0], pairs[:, 1]
            active = jnp.concatenate([m.active for m in manifolds])
            hazards = (
                (roles[i] * roles[j] == 3)
                & active
                & ~state.collision_matrix[i, j].astype(bool)
            )
            return reward, {**info, "event": reward, "excluded_hazard": hazards.any()}

        env.compute_reward_info = audit
        return sample, env, params, fixed

    for line in sys.stdin:
        packet = json.loads(line)
        if "seed" in packet:
            sample, env, params, fixed = factory(packet["size"])
            rng = jax.random.PRNGKey(packet["dynamics"])
            start = sample(jax.random.PRNGKey(packet["seed"]))
            obs, state = env.reset(rng, params, override_reset_state=start)
            reply = {
                "scene": pack(state, params, fixed),
                "jax": jax.__version__,
                "jax2d": version("jax2d"),
            }
        else:
            rng, key = jax.random.split(rng)
            cmd = jnp.asarray(packet["action"], jnp.float32)
            obs, state, reward, done, info = env.step(key, state, cmd, params)
            reply = {
                "reward": float(reward),
                "done": bool(done),
                "event": int(info["event"]),
                "goal": bool(info["GoalR"]),
                "excluded_hazard": bool(info["excluded_hazard"]),
                "step": int(state.timestep),
            }
        reply["obs"] = {
            k: np.asarray(v).tolist()
            for k, v in vars(obs).items()
            if k != "attention_mask"
        }
        print(
            json.dumps(reply, allow_nan=False, separators=(",", ":")),
            file=sys.__stdout__,
            flush=True,
        )


def topology(scene):
    """Only immutable binding and automatic-motor metadata used by the adapter."""
    data = scene["env_state"]
    bodies = data["polygon"] + data["circle"]
    return SimpleNamespace(
        scene=scene,
        fixed=scene["static_env_params"],
        slots=[b["id"] for b in bodies if b["active"] and b["inverse_mass"]],
        joints=[j for j in data["joint"] if j["active"]],
        thrusters=[t for t in data["thruster"] if t["active"]],
    )


def excluded(scene):
    data = scene["env_state"]
    bodies = data["polygon"] + data["circle"]
    return [
        [a["id"], b["id"]]
        for a in bodies
        for b in bodies
        if a["active"]
        and b["active"]
        and a["role"] == 1
        and b["role"] == 3
        and not data["collision_matrix"][a["id"]][b["id"]]
    ]


def features(level, fields):
    from playgrad.entity_policy import records

    data = {
        k: np.asarray(
            v,
            bool
            if k.endswith("_mask")
            else np.int32
            if k.endswith("_indexes")
            else np.float32,
        )
        for k, v in fields.items()
    }
    return records(level, SimpleNamespace(**data))


def choose(actor, rows, active):
    from playgrad.entity_policy import infer
    from playgrad.family_task import commands

    if actor is None or not active:
        return [0.0] * 6
    return commands(np.asarray(infer(actor, rows))[active], active).tolist()


def trial(request, packet, fixture, actor, cpu, initial, horizon):
    from playgrad.families import inputs

    reply = request(packet)
    scene = reply["scene"]
    if digest(scene) != digest(fixture["scene"]):
        raise ValueError("independent native generation drift")
    native_level = topology(scene)
    active = inputs(native_level)[0]
    if active != cpu["active"]:
        raise ValueError("binding mask drift")
    history = []
    for t in range(1, horizon + 1):
        rows = features(native_level, reply["obs"])
        cmd = choose(actor, rows, active)
        if t == 1:
            feature_gap = float(np.max(np.abs(initial - rows)))
            action_gap = float(
                np.max(np.abs(np.subtract(cmd, choose(actor, initial, active))))
            )
            if feature_gap > 1.0e-5 or action_gap > 1.0e-5:
                raise ValueError(f"opening mismatch {feature_gap} {action_gap}")
        reply = request({"action": cmd})
        if (
            reply["step"] != t
            or reply["goal"] != (reply["event"] == 1)
            or reply["done"]
            != (reply["event"] != 0 or t >= scene["env_params"]["max_timesteps"])
        ):
            raise ValueError("native event or end mismatch")
        if reply["excluded_hazard"] and reply["event"] != -1:
            raise ValueError("hazard priority failure")
        history.append(
            {
                **{k: v for k, v in reply.items() if k != "obs"},
                "action": cmd,
                "features_sha256": digest(rows.tolist()),
            }
        )
        if reply["done"]:
            break
    result = {
        "score": sum(f["reward"] for f in history),
        "steps": len(history),
        "event": reply["event"],
        "window_end": not reply["done"],
        "excluded_hazard": reply["excluded_hazard"],
        "opening_feature_error": feature_gap,
        "opening_action_error": action_gap,
        "commands_sha256": digest([f["action"] for f in history]),
    }
    return result, history


def evaluate(run, out):
    from playgrad import entity_epoch as epoch
    from playgrad import entity_policy as policy

    started = time.monotonic()
    report = read(run / "evaluation.json")
    if (
        read(run / "terminal.json")["status"] != "completed"
        or report["method"] != "shared symbolic entity PPO"
    ):
        raise ValueError("requires a completed entity PPO pilot")
    for name in ("scenes.json.gz", "ckpt/actor_000000.npz", "ckpt/actor_000008.npz"):
        if report["artifacts"][name] != sha(run / name):
            raise ValueError("changed training artifact " + name)
    fixtures = json.loads(gzip.decompress((run / "scenes.json.gz").read_bytes()))
    train_excluded = [
        r["seed"] for r in fixtures if r["split"] == "train" and excluded(r["scene"])
    ]
    fixtures = [r for r in fixtures if r["split"] == "dev"]
    cpus = report["development"]["episodes"]
    actors = {"idle": None, "initial": policy.load(run, 0), "trained": policy.load(run)}
    episodes = []
    traces = []
    env = {
        **os.environ,
        "PYTHONPATH": "/work:/work/upstream/Kinetix",
        "JAX_PLATFORMS": "cpu",
    }
    with subprocess.Popen(
        [".venv-kinetix/bin/python", "-m", "reference.entity_epoch", "--native"],
        text=True,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        versions = {}

        def request(packet):
            print(json.dumps(packet, allow_nan=False), file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("native worker stopped")
            response = json.loads(line)
            if "seed" in packet:
                versions.update({k: response[k] for k in ("jax", "jax2d")})
            return response

        try:
            for i, (row, cpu) in enumerate(zip(fixtures, cpus, strict=True)):
                size = row["size"]
                index = report["base_index"] + i % report["dev_per_size"]
                if cpu["seed"] != row["seed"] or row["seed"] != seed_for(
                    size, "dev", index
                ):
                    raise ValueError("development split mismatch")
                packet = {
                    "size": size,
                    "seed": row["seed"],
                    "dynamics": seed_for(size, "dev", index, "dynamics"),
                }
                initial = epoch.Lane(row).obs()
                episode = {
                    **packet,
                    "reset_sha256": digest(row["scene"]),
                    "excluded_hazard_pairs": excluded(row["scene"]),
                    "active": cpu["active"],
                }
                for mode, actor in actors.items():
                    ref, history = trial(
                        request,
                        packet,
                        row,
                        actor,
                        cpu,
                        initial,
                        report["development_horizon"],
                    )
                    episode[mode] = {
                        "original": ref,
                        "cpu": cpu[mode],
                        "same_event": ref["event"] == cpu[mode]["event"],
                    }
                    traces.append({**packet, "mode": mode, "frames": history})
                episodes.append(episode)
                print(
                    row["seed"],
                    [episode[k]["original"]["event"] for k in MODES],
                    flush=True,
                )
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
        if proc.returncode:
            raise RuntimeError("original environment failed")
    metrics = {}
    for mode in MODES:
        paired = [row[mode] for row in episodes]
        summary = {"same_event": sum(r["same_event"] for r in paired)}
        for side in ("original", "cpu"):
            summary[side] = {
                "wins": sum(r[side]["event"] == 1 for r in paired),
                "hazards": sum(r[side]["event"] == -1 for r in paired),
                "steps": sum(r[side]["steps"] for r in paired),
                "mean_score": sum(r[side]["score"] for r in paired) / len(paired),
            }
        metrics[mode] = summary
    if sha(run / "ckpt/actor_000008.npz") != report["frozen_sha256"]:
        raise ValueError("frozen actor changed")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "original-frames.json.gz"
    path.write_bytes(
        gzip.compress(
            json.dumps(
                traces, sort_keys=True, allow_nan=False, separators=(",", ":")
            ).encode(),
            mtime=0,
        )
    )
    base = Path("upstream/Kinetix/kinetix/environment")
    sources = [
        Path(__file__).relative_to(Path.cwd()),
        Path("playgrad/entity_policy.py"),
        Path("locks/sources.txt"),
        base / "env.py",
        base / "spaces.py",
        base / "ued/ued.py",
    ]
    result = {
        "protocol": "Independent continuous closed-loop evaluation. Seed-regenerated Kinetix symbolic entities and Jax2D dynamics.",
        "count": len(episodes),
        "metrics": metrics,
        "episodes": episodes,
        "versions": versions,
        "train_excluded_hazard_seeds": train_excluded,
        "frames_sha256": sha(path),
        "training_sha256": sha(run / "evaluation.json"),
        "frozen_sha256": report["frozen_sha256"],
        "sources": {str(p): sha(p) for p in sources},
        "seconds": time.monotonic() - started,
    }
    write(out / "original.json", result)
    print(metrics, flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--native"]:
        import contextlib

        with contextlib.redirect_stdout(sys.stderr):
            native()
    else:
        parser = argparse.ArgumentParser()
        parser.add_argument("run", type=Path)
        parser.add_argument("out", type=Path)
        args = parser.parse_args()
        evaluate(args.run, args.out)
