"""Final EMA specialists in the inspector. The reference recording never enters inference."""

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import runtime
from .files import read, sha

ROOT = Path("reports/official")
LABELS = {
    "transfer-h4-001": "H4 stock",
    "transfer-h4-matched-001": "H4 matched stock",
    "transfer-h4-disk-001": "H4 disk correction",
    "transfer-wheel-001": "Wheel",
    "transfer-arm-001": "Arm",
    "transfer-large-001": "H16",
}


@lru_cache(maxsize=2)
def _panel(root):
    summary = read(root / "summary.json")
    if summary["protocol_sha256"] != sha(root / "protocol.json") or summary[
        "layouts_sha256"
    ] != sha(root / "layouts.json"):
        raise ValueError("Changed transfer panel")
    return summary, read(root / "protocol.json"), read(root / "layouts.json")


@lru_cache(maxsize=1)
def catalog():
    """Match both symbolic and action widths using the locked panel membership."""
    result = {}
    for job, title in LABELS.items():
        folder = ROOT / "portable" / job
        if not (folder / "actor.npz").is_file():
            continue
        root = ROOT / "cross-level"
        if job == "transfer-large-001":
            root = root / "large"
        summary, protocol, layouts = _panel(root)
        source = protocol["runs"][job]
        spec = read(folder / "policy_spec.json")
        origin = spec["provenance"]
        timing = read(folder / "timing.json")
        if not (
            timing["exact"]
            and timing["policy_sha256"] == sha(folder / "policy_spec.json")
            and timing["panel_sha256"] == sha(root / "summary.json")
            and origin["actor"] == "ema"
            and origin["job"] == job
            and origin["source_spec_sha256"] == source["policy"]
            and origin["checkpoint_sha256"] == source["checkpoints"]["final"]["sha256"]
            and origin["update"] == source["checkpoints"]["final"]["update"]
            and spec["network"]["hist_dim"] == source["observation"]
            and spec["network"]["action_dim"] == source["action"] == 6
            and spec["task"]["env"] == source["level"]
        ):
            raise ValueError("Unverified final specialist")
        for name, case in summary["runs"][job]["cases"].items():
            if any(layouts[name][k] != source[k] for k in ("observation", "action")):
                raise ValueError("Incompatible transfer layout")
            label = f"{title} · {source['gpu']} · final EMA"
            result.setdefault("kinetix/" + name, {})[job] = {
                "label": label,
                "training": source["level"],
                "update": origin["update"],
                "weights": origin["weights_sha256"],
                "width": source["observation"],
                "active": case["active"],
                "shared": case["shared"],
                "scene": layouts[name]["scene"],
                "root": root,
                "final": case["final"],
            }
    return result


def _entry(task, job):
    entry = catalog().get(task, {}).get(job)
    if not entry:
        raise ValueError("No final specialist for this task and checkpoint")
    return entry


@lru_cache(maxsize=6)
def _load(job):
    from scripts.transfer_infer import predictor

    return predictor(ROOT / "portable" / job)


@lru_cache(maxsize=8)
def _observer(task):
    import jax

    from .observations import make_observer

    sim = runtime.level(task)
    # The flat source renderer uses poses, velocities and scene constants.
    # Contact attention exists only in the entity schema.
    empty = np.zeros((len(sim.bodies),) * 2, dtype=bool)
    return jax.jit(make_observer(sim, "symbolic_flat")), empty


def observation(task, state):
    from .observations import observe_state

    fn, empty = _observer(task)
    if not all(np.isfinite(state[k]).all() for k in ("q", "v")):
        raise ValueError("Non-finite simulator input")
    return np.asarray(observe_state(fn, state, empty))


def action(task, state, job):
    _entry(task, job)
    x = observation(task, state)
    result = _load(job)(x)
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError("Invalid final EMA action")
    return result.tolist()


@lru_cache(maxsize=16)
def recording(task, job):
    """Original Jax2D controls and scores by decision. No state or network inputs."""
    entry = _entry(task, job)
    level = task.removeprefix("kinetix/")
    root = entry["root"]
    expected = entry["final"]
    tape = root / "episodes" / job / level / "final/native.npz"
    if (
        sha(tape) != expected["trajectory"]
        or sha(Path("upstream/Kinetix/kinetix/levels") / (level + ".json"))
        != entry["scene"]
    ):
        raise ValueError("Changed original trajectory or layout")
    with np.load(tape, allow_pickle=False) as archive:
        commands = archive["actions"]
        rewards = archive["rewards"]
    n = expected["steps"]
    if not (
        0 < n <= 256
        and commands.shape == (n, 6)
        and rewards.shape == (n,)
        and (np.abs(commands) <= 1).all()
        and np.isfinite(rewards).all()
        and abs(float(rewards.sum()) - expected["score"]) <= 5e-6
    ):
        raise ValueError("Invalid original trajectory")
    return {
        **{k: v for k, v in entry.items() if k != "root"},
        "commands": commands.tolist(),
        "scores": np.cumsum(rewards, dtype=np.float64).tolist(),
    }
