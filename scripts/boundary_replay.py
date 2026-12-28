"""Kinetix paired replay, frozen upstream EMA actors and two independently loaded full models."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from playgrad.supervisor import run
from scripts import transfer_drift as drift
from scripts.boundary_compile import MODELS, TASK, build_model, xml_hash
from scripts.contact_parity import summary
from scripts.official_nabla import package_check, require

MODES = ("open", "closed")
UPDATES = (*range(0, 24414, 1220), 24414)


def load_actor(path, policy, update, task=TASK):
    """Same EMA tree and official NumPy conversion as reference.official_bridge_policy.load."""
    from nablapo.core import checkpoint
    from nablapo.policy import Policy
    from nablapo.policy.spec import flat_params

    arrays, meta = checkpoint.read(path)
    require(
        meta["actor"] == "ema" and meta["update"] == update,
        "wrong deployment checkpoint",
    )
    require(
        policy["network"]["family"] == "mlp" and policy["task"]["env"] == task,
        "wrong actor type",
    )
    layers = len(policy["network"]["hidden"]) + 1
    tree = {
        "net": [[arrays[f"actor/['net'][{i}][{j}]"] for j in range(2)] for i in range(layers)],
        "obs_norm": tuple(arrays[f"actor/['obs_norm'][{i}]"] for i in range(2)),
    }
    return Policy(policy, flat_params(tree))


def load_cases(spec, task=TASK):
    package_check("cheetah-run")
    policy = read("actors/policy_spec.json")
    require(
        spec["task"] == task and tuple(row["update"] for row in spec["checks"]) == UPDATES,
        "wrong suite",
    )
    cases = []
    for row in spec["checks"]:
        u = row["update"]
        path = Path(f"actors/actor_{u:06d}.npz")
        tape = Path(f"reference/{u:06d}.npz")
        require(
            sha(path) == row["actor"] and sha(tape) == row["trace_sha256"],
            "wrong actor or original tape",
        )
        actor = load_actor(path, policy, u, task)
        with np.load(tape) as archive:
            ref = {
                k.removeprefix("original_"): archive[k]
                for k in archive.files
                if k.startswith("original_")
            }
        require(len(ref["actions"]) == row["original"]["steps"], "incomplete original tape")
        # CPU BLAS implementations may differ at deployment. Retain actual residuals.
        pred = np.stack([drift.predict(actor, o) for o in ref["observations"]])
        row["same_observation_max_command_delta"] = float(np.max(abs(pred - ref["actions"])))
        cases.append((actor, ref))
    return cases


def device_engine(level, build, coupled):
    import jax
    import nablaengine
    from nablaengine import jax_ffi

    from playgrad.engine import Engine

    require(nablaengine.__version__ == build["version"] == "1.0.5", "wrong engine")
    cache = Path(os.environ["DK_CACHE_DIR"])
    require(sha(cache / build["library"]) == build["sha256"], "unverified CPU library")
    if coupled:
        from playgrad.planar_engine import PlanarEngine

        engine = PlanarEngine(level)
    else:
        engine = Engine(level.model, level.scene, level.reset())
    info = engine.info
    require(
        info["key"] == build["key"] and info["engine"] == "forest" and not info["built"],
        "unexpected FFI build",
    )
    jax_ffi.read_diagnostics(reset=True)
    return (
        engine,
        jax_ffi.read_diagnostics,
        {
            "engine": info["engine"],
            "key": info["key"],
            "device": jax.devices()[0].device_kind,
        },
    )


def compiled_advance(engine, count, *, coupled=False):
    import jax
    import jax.numpy as jnp

    initial = state = engine.reset(count)

    @jax.jit
    def step(state, action, active):
        # Finished lanes re-enter the kernel at reset. They do not contribute samples.
        current = jax.tree.map(
            lambda a, b: jnp.where(active.reshape((count,) + (1,) * (a.ndim - 1)), a, b),
            state,
            initial,
        )
        if coupled:
            nxt, active_mask = engine.trace_step(current, action)
            return nxt, jnp.sum(active_mask & engine.level.physical, axis=(1, 2))
        nxt, (_, _, pairs, dist) = engine.trace_step(current, action)
        return nxt, jnp.sum((pairs >= 0) & (dist <= 0), axis=(1, 2))

    def advance(actions, active):
        nonlocal state
        state, contacts = step(state, actions, active)
        return jax.device_get((state.q, state.v, state.reward, state.event, state.score, contacts))

    return advance


def local_stepper(level, count):
    """Stage check only. Level.step uses the original full model, via CPU MuJoCo."""
    states = [level.reset() for _ in range(count)]

    def advance(actions, active):
        for i in np.flatnonzero(active):
            states[i] = level.step(states[i], actions[i])
        return (
            *[np.asarray([s[k] for s in states]) for k in ("q", "v", "reward", "event", "score")],
            np.array([len(s["contacts"]) for s in states]),
        )

    return advance, dict, {"engine": "mujoco_cpu", "device": "cpu"}


def paired(level, cases, advance):
    import jax
    import jax.numpy as jnp

    from playgrad.observations import initial_contacts, make_observer

    n = len(cases)
    horizon = level.params["max_timesteps"]
    renderer = jax.jit(jax.vmap(make_observer(level, "symbolic_flat"), in_axes=(0, 0, None)))
    mask = jnp.asarray(initial_contacts(level))
    q, v = (np.tile(np.array(level.reset()[k], np.float32), (n * 2, 1)) for k in ("q", "v"))
    length = np.array([len(ref["actions"]) for _, ref in cases] + [horizon] * n)
    active = np.ones(2 * n, bool)
    frames = [
        {
            "q": [q[i]],
            "v": [v[i]],
            "observations": [],
            "actions": [],
            "rewards": [],
            "contacts": [],
            "scores": [],
            "events": [],
        }
        for i in range(n * 2)
    ]
    for t in range(horizon):
        obs = np.asarray(renderer(jnp.asarray(q, jnp.float32), jnp.asarray(v, jnp.float32), mask))
        actions = np.zeros((2 * n, 6), np.float32)
        for i in np.flatnonzero(active):
            actor, ref = cases[i % n]
            actions[i] = ref["actions"][t] if i < n else drift.predict(actor, obs[i])
        q, v, rewards, events, scores, contacts = advance(actions, active)
        fields = {
            "q": q,
            "v": v,
            "observations": obs,
            "actions": actions,
            "rewards": rewards,
            "contacts": contacts,
            "scores": scores,
            "events": events,
        }
        for i in np.flatnonzero(active):
            for key, data in fields.items():
                frames[i][key].append(data[i])
        active &= (events == 0) & (t + 1 < length)
        if not active.any():
            break
    require(not active.any(), "replay did not finish")
    return [{k: np.asarray(v) for k, v in f.items()} for f in frames]


def measure(spec, label, cpu, out):
    import jax

    require(jax.default_backend() == ("cpu" if cpu else "gpu"), "wrong runtime")
    specialized = spec["check"] in ("joint-static", "joint-profile")
    joint = specialized or spec["check"] == "joint-replay"
    coupled = joint and label == "coupled"
    if joint:
        from scripts import joint_compile

        level = joint_compile.build_model(spec["task"], label)
    else:
        level = build_model(label)
    build = spec["models"][label]
    require(xml_hash(level) == build["xml"], "wrong contact model")
    rows = spec["checks"]
    n = len(rows)
    engine = None
    if cpu:
        advance, diagnostics, info = local_stepper(level, 2 * n)
        if coupled:
            from scripts.planar_probe import diagnostic

            engine = diagnostic(level)
    else:
        engine, diagnostics, info = device_engine(level, build, coupled)
    if specialized:
        require(coupled, "specialization only applies to coupled physics")
        engine = engine.specialize()
        info["solver"] = "static"
        if cpu:
            info["engine"] = engine.backend
    if not cpu or specialized:
        advance = compiled_advance(engine, 2 * n, coupled=coupled)
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("once", RuntimeWarning)
        cases = load_cases(spec, level.level_id)
        traces = paired(level, cases, advance)
    counts = diagnostics()
    for i, row in enumerate(rows):
        ref = cases[i][1]
        contents = {}
        for k, mode in enumerate(MODES):
            trace = traces[i + k * n]
            require(
                all(np.isfinite(x).all() for x in trace.values()),
                "nonfinite trajectory",
            )
            steps = len(trace["actions"])
            if mode == "open":
                np.testing.assert_array_equal(trace["actions"], ref["actions"][:steps])
            event = {
                1: "goal",
                -1: "hazard",
                0: "timeout" if steps == level.params["max_timesteps"] else "prefix",
            }[int(trace["events"][-1])]
            require(mode == "open" or event != "prefix", "closed loop incomplete")
            metrics = drift.compare(ref, trace, event, spec.get("active", [4]), row["nominal"])
            metrics["accumulated_score"] = float(trace["scores"][-1])
            row[mode] = metrics
            contents.update({f"{mode}_{key}": arr for key, arr in trace.items()})
        file = out / f"{row['update']:06d}.npz"
        np.savez_compressed(file, **contents)
        row["replay_sha256"] = sha(file)
    errors = {
        k: v
        for k, v in counts.items()
        if v
        and any(
            s in k
            for s in (
                "nonfinite",
                "overflow",
                "unsupported",
                "singular",
                "mismatch",
                "nonconv",
                "iteration_limit",
            )
        )
    }
    nominal = [
        abs(row["closed"]["score_minus_nominal"]) for row in rows if row["nominal"] is not None
    ]
    result = {
        "runtime": info,
        "xml": build["xml"],
        "diagnostics": counts,
        "solver_warnings": errors,
        "checks": rows,
        "same_observation_max_command_delta": max(
            row["same_observation_max_command_delta"] for row in rows
        ),
        "nominal_comparisons": len(nominal),
        "closed_mean_abs_nominal_delta": float(np.mean(nominal)),
        "warnings": sorted(
            {str(w.message) for w in recorded if issubclass(w.category, RuntimeWarning)}
        ),
        "summary": {mode: summary(rows, mode) for mode in MODES},
    }
    write(out / "result.json", result)
    print(label, info, result["summary"], errors, flush=True)
    if joint and engine is not None:
        from playgrad.families import inputs
        from playgrad.planar_bridge import gradients

        require(inputs(level)[0] == spec["active"], "wrong active bindings")
        commands = np.stack([ref["actions"][:8] for _, ref in cases])
        probe = gradients(engine, commands)
        probe["updates"] = list(UPDATES)
        probe["cumulative_diagnostics"] = diagnostics()
        write(out / "gradients.json", probe)
        print(
            label,
            "finite VJP",
            probe["finite"],
            "inactive peak",
            probe["disconnected_peak"],
            flush=True,
        )

        from scripts.planar_speed import measure as speed_check

        speed = speed_check(engine, commands)
        speed["cumulative_diagnostics"] = diagnostics()
        write(out / "speed.json", speed)
        if spec["check"] == "joint-profile":
            from scripts.planar_profile import profile
            profile(engine, commands, speed, out, diagnostics)


def worker(target, cpu):
    spec = read("official.json")
    task = spec["task"]
    if spec["check"] in ("joint-replay", "joint-static", "joint-profile"):
        from scripts import joint_compile

        require(joint_compile.SOURCES.get(task) == spec["source"], "wrong source")
        labels = ("coupled",) if spec["check"] in ("joint-static", "joint-profile") else joint_compile.MODELS
    else:
        require(spec["check"] == "boundary-replay" and task == TASK, "wrong package")
        labels = MODELS
    if not cpu:
        require(
            os.environ.get("PLAYGRAD_CHECK") == spec["check"]
            and os.environ.get("PLAYGRAD_ENGINE") == "control",
            "wrong runtime",
        )
    results = {}
    for label in labels:
        root = target / label
        root.mkdir()
        subprocess.run(
            [
                sys.executable,
                __file__,
                "--model",
                label,
                str(root),
                "cpu" if cpu else "cuda",
            ],
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            check=True,
        )
        result = read(root / "result.json")
        results[label] = {k: v for k, v in result.items() if k not in ("checks", "diagnostics")}
    write(
        target / "evaluation.json",
        {
            "task": task,
            "cpu_preflight": cpu,
            "check": spec["check"],
            "models": results,
            "inference": "NablaPO NumPy Policy on symbolic_flat with one canonical start per actor",
            "source": spec["source"],
            "comparison_limit": "Nominal training evaluations used JAX, TF32 and repeated resets.",
        },
    )


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv and argv[0] == "--model":
        _, label, path, backend = argv
        measure(read("official.json"), label, backend == "cpu", Path(path))
    elif len(argv) == 2 and argv[0] == "--cpu":
        target = Path(argv[1])
        run([sys.executable, __file__, "--cpu-child", str(target)], target)
    elif len(argv) == 2 and argv[0] == "--cpu-child":
        worker(Path(argv[1]), True)
    else:
        out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
        require(
            out.parent == Path("/outputs") and out.name not in ("", ".", ".."),
            "unsafe output",
        )
        if argv == ["--child"]:
            worker(out, False)
        else:
            require(not argv, "unknown arguments")
            left = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
            run([sys.executable, __file__, "--child"], out, min(600, left))
