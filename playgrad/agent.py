"""Run the saved state-based pilots from the inspector."""
from functools import lru_cache
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from . import aim
from .runtime import AIM, AIM2D, CRAFT, THRUST

PILOT = Path("reports/pilot")


@lru_cache
def predictor(name):
    from .evaluate import policy
    return policy(PILOT/name, 128)


PHYSICAL_RUN = Path("reports/modal/h4-nablapo-001/task")
REINFORCE_RUN = Path("reports/critic-free/run")
LABELS = {"nablapo":"NablaPO", "ppo":"PPO", "shac":"SHAC"}


@lru_cache
def thrust_choices():
    choices = {"demo": ("NablaPO · alignment demo", PHYSICAL_RUN, 64)}
    from .files import read, sha
    root = Path("reports/dense/play")
    if (root/"actors.json").is_file():
        for row in read(root/"actors.json"):
            method, seed, step = row["method"], row["seed"], row["update"]
            if method not in LABELS or seed not in (92,93,94) or step not in range(257):
                raise ValueError("Unexpected H4 development selection")
            run = root/f"{method}-{seed}"
            if (sha(run/f"ckpt/actor_{step:06d}.npz") != row["actor_sha256"]
                    or sha(run/"policy_spec.json") != row["policy_spec_sha256"]):
                raise ValueError("Selected H4 policy changed")
            choices[f"peak-{method}-{seed}"] = (
                f"{LABELS[method]} · seed {seed} · peak {row['wins']}/32 · update {step}",run,step)
    for method, label in (("nablapo", "NablaPO"), ("ppo", "PPO"), ("shac", "SHAC")):
        run = Path("reports/modal")/f"native-{method}-001/task"
        for step in range(0, 257, 32):
            if (run/f"ckpt/actor_{step:06d}.npz").is_file():
                choices[f"{method}-{step}"] = (f"{label} · native · update {step}", run, step)
    # Suffixes align with the native pilot files. These count 256-decision
    # blocks, not REINFORCE optimizer steps.
    for step in range(0, 257, 32):
        if (REINFORCE_RUN/f"ckpt/actor_{step:06d}.npz").is_file():
            label = f"REINFORCE · original Jax2D training · {step*256:,} decisions"
            choices[f"reinforce-{step}"] = (label, REINFORCE_RUN, step)
    return choices


@lru_cache
def thrust_policy(choice="demo"):
    from .inference import load
    if choice not in thrust_choices():
        raise ValueError("Unknown h4 policy")
    _, run, step = thrust_choices()[choice]
    return load(run, step)


def strength(state, choice="demo"):
    # Read only the same four observables used by ThrustControl. No seed, future
    # trajectory or simulator-specific state enters the policy.
    q,v = np.asarray(state["q"]), np.asarray(state["v"])
    obs = np.concatenate((q[:2]-q[6:8], v[:2]-v[6:8]))
    return float((thrust_policy(choice)(obs)[0]+1.)*.5)


@lru_cache
def family_choices():
    """Discover completed, independently replayed actors at server startup."""
    from .files import read, sha
    runs = {}
    summary = Path("reports/dense/family-summary.json")
    peaks = {r["run"]:r for r in read(summary)["rows"] if r["status"]=="scored"} if summary.exists() else {}
    for path in sorted(Path("reports/modal").glob("*/task/training.json")):
        run = path.parent
        meta = read(path)
        if (meta.get("method") in LABELS and "level" in meta
                and (run/"mujoco_cpu.json").is_file()
                and (run/f"ckpt/actor_{meta['updates']:06d}.npz").is_file()):
            options = runs.setdefault("kinetix/"+meta["level"], {})
            if meta.get("objective")=="kinetix_native":
                dense = run.parent.name.startswith("dense-")
                name = LABELS[meta["method"]]
                tag = f"seed {meta['seed']}" if dense else "native"
                row = peaks.get(run.parent.name)
                if row and row["receipt_sha256"] != sha(run.parent/"receipt.json"):
                    raise ValueError("Family receipt changed")
                peak = row["peak"]["update"] if row and row["peak"]["wins"] else None
                for step in meta["checkpoints"]:
                    if dense and step not in (0,16,32,48,64,peak):
                        continue
                    mark = ""
                    if step == peak:
                        actor = run/f"ckpt/actor_{step:06d}.npz"
                        receipt = read(run.parent/"receipt.json")
                        if sha(actor)!=receipt["hashes"][f"task/ckpt/{actor.name}"]:
                            raise ValueError("Selected motor actor changed")
                        mark = f" · peak {row['peak']['wins']}/32"
                    options[f"{run.parent.name}-{step}"] = (f"{name} · {tag}{mark} · update {step}",run,step)
            else:
                options["demo"] = ("NablaPO · progress demo",run,meta["updates"])
    return runs


@lru_cache
def family_runs():
    return {name: choices.get("demo",next(iter(choices.values())))[1]
            for name,choices in family_choices().items()}


@lru_cache
def family_policy(task, choice="demo"):
    from .inference import load
    from .files import read
    from .families import digest, inputs
    from .runtime import level
    options=family_choices()[task]
    if choice=="demo" and choice not in options:
        choice=list(options)[-1]
    if choice not in options:
        raise ValueError("Unknown motor policy")
    _,run,step = options[choice]
    meta = read(run/"training.json")
    sim = level(task)
    if (digest(sim.scene) != meta["scene_sha256"] or digest(sim.xml) != meta["xml_sha256"]
            or inputs(sim)[0] != meta["active"]):
        raise ValueError("Saved policy belongs to a different scene or control layout")
    return sim, meta["active"], load(run, step)


def action(task, state, choice="demo"):
    if state.get("terminated") or state.get("truncated"):
        return None
    if choice.startswith("transfer-"):
        from .viewer_transfer import action as transfer_action
        return transfer_action(task, state, choice)
    if choice == "local-ppo":
        from .level_epoch import action as local_action
        return local_action(Path("reports/level-epochs"), task, state)
    if choice in ("player-0", "player-4", "player-8"):
        from .player_policy import action as shared
        from .player_episode import native_action
        command = shared(Path("reports/player-epoch"), task, state, int(choice.split("-")[1]))
        return native_action(task, command)
    if task == THRUST:
        return [0, 0, 0, 0, strength(state, choice), 0]
    if task in family_runs():
        from .family_task import features, commands
        sim, active, policy = family_policy(task,choice)
        q, v = (np.asarray(state[k]) for k in ("q", "v"))
        return commands(policy(features(sim, q, v)), active).tolist()
    if task == AIM2D:
        from .aim2d_train import action as shoot
        return shoot(state)
    if task == AIM:
        if state["shots"]:
            return None
        error = aim.error(jnp.array(state["target"]), jnp.array(state["view"]))
        dx, dy = predictor("aim")(error[None])[0]
        return [round(1000*float(dx)), round(1000*float(dy)), 1]
    if task == CRAFT:
        if state["completed"] or not state["grid_size"] or state["ticks"] >= 36:
            return None
        if state["output"]:
            return {"kind": "output"}
        if not state["book_open"]:
            return {"kind": "book_toggle"}
        from .craft_train import inputs, logits
        with np.load(PILOT/"craft/policy.npz", allow_pickle=False) as f:
            scores = logits(jnp.asarray(f["weights"]), *inputs([state]))
        return {"kind": "book_entry", "index": int(scores.argmax())}
    raise ValueError(task)
