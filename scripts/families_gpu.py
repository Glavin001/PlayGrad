"""One immutable model per candidate worker. No scheduler, cloud API or auto-downloads."""
import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.engine import Camera, Engine, require_cuda
from playgrad.families import compare, model_info, unpack
from playgrad.files import sha, write


def simulate(sim, commands, count):
    """One constant control per row, masked after its first terminal result."""
    def advance(current, _):
        nxt = sim.step(current, commands)
        stop = (current.event != 0) | (current.step >= sim.level.params["max_timesteps"])

        def select(old, new):
            return jnp.where(stop.reshape(stop.shape+(1,)*(old.ndim-1)), old, new)

        state = jax.tree.map(select, current, nxt)
        return state, state

    return jax.lax.scan(advance, sim.reset(len(commands)), None, length=count)[1]


def extract(states, k):
    rows = []
    for i in range(states.q.shape[0]):
        row = {name: np.asarray(getattr(states, name)[i, k]).tolist()
               for name in ("q", "v", "warm", "step", "score", "event", "reward", "distance")}
        rows.append(row)
        if row["event"]:
            break
    return rows


def motion(sim, case, reference):
    keys = list(case["actions"])
    commands = jnp.array([case["actions"][name] for name in keys], jnp.float32)
    count = max(len(rows["jax2d"]) for rows in reference.values())
    replay = jax.jit(lambda a: simulate(sim, a, count))
    seq = jax.device_get(replay(commands))
    reversed_seq = jax.device_get(replay(commands[::-1]))
    if not all(np.isfinite(arr).all() for arr in (*seq, *reversed_seq)):
        raise FloatingPointError("Nonfinite replay")
    for original, reversed_rows in zip(seq, reversed_seq, strict=True):
        np.testing.assert_allclose(original, reversed_rows[:, ::-1], atol=1.e-5, rtol=1.e-5, equal_nan=False)
    rows = {}
    for i, name in enumerate(keys):
        trace = extract(seq, i)
        rows[name] = dict(trace=trace, comparisons={
            backend: compare(sim.level, trace, truth) for backend, truth in reference[name].items()})
    return rows


def sensitivity(sim, case):
    """One decision (usually two substeps). Distinct output coordinate per input."""
    channels = np.array([r["binding"] for r in case["probes"]], dtype=np.int32)
    components = jnp.array([r["component"] for r in case["probes"]], dtype=jnp.int32)
    n = len(channels)
    if not n:
        return []
    base = jnp.broadcast_to(jnp.array(case["probe"], jnp.float32), (n, 6))
    directions = jnp.eye(6)[channels]

    def measure(actions):
        state = sim.step(sim.reset(n), actions)
        return state.v[jnp.arange(n), components], state.event

    fwd = jax.jit(measure)
    center, event = fwd(base)
    finite, switched = [], []
    for h in case["h"]:
        lo, before = fwd(base-h*directions)
        hi, after = fwd(base+h*directions)
        finite.append(np.asarray((hi-lo)/(2*h)))
        switched.append(np.asarray((before != event) | (after != event)))
    # Choose reference scales without seeing the adjoint.
    indices = [next((i for i in range(len(finite)-1)
                     if not (switched[i][k] or switched[i+1][k])
                     and abs(finite[i][k]-finite[i+1][k]) <= .001+.05*abs(finite[i][k])), None)
               for k in range(n)]
    gradient = np.asarray(jax.jit(jax.grad(lambda a: measure(a)[0].sum()))(base))
    if not all(np.isfinite(np.asarray(x)).all() for x in [center, gradient, *finite]):
        raise FloatingPointError("Nonfinite sensitivity")
    missing = sorted(set(range(6))-set(channels))
    rows = []
    for k, item in enumerate(case["probes"]):
        idx = indices[k]
        slope = float(gradient[k, channels[k]])
        fd = None if idx is None else float(finite[idx][k])
        rows.append(dict(item, velocity=float(center[k]), gradient=gradient[k].tolist(),
                         disconnected_max=float(np.abs(gradient[k, missing]).max(initial=0.)),
                         adjoint=slope, fd=[float(v[k]) for v in finite], event_change=[bool(v[k]) for v in switched],
                         reference=fd, chosen_h=case["h"][idx] if idx is not None else None,
                         agrees=bool(fd is not None and abs(slope-fd) <= .001+.05*abs(fd))))
    return rows


def evaluate(level, case, references, info, out, result, render, *, tape_only=False):
    require_cuda()
    from nablaengine import jax_ffi

    engine = Engine(level.model, case["scene"], case["reset"])
    result.update(actual_backend=engine.backend, device=jax.devices()[0].device_kind,
                  build={k: engine.info[k] for k in ("arch", "built", "engine", "key", "maxcon", "nefc", "version")})
    if engine.info["arch"] != info["target"]["arch"]:
        raise ValueError("Engine target mismatch")
    jax_ffi.read_diagnostics(reset=True)
    try:
        from playgrad.device_trace import capture
        if not tape_only:
            result["motion"] = motion(engine, case, references)
            result["permutation"] = True
            result["sensitivities"] = sensitivity(engine, case)
        destination = out/"decisions.npz"
        result["native_replay"] = capture(engine, destination)
        if tape_only:
            result["trace_sha256"] = sha(destination)
            return
        if render:
            from PIL import Image
            poses = [case["reset"]["q"], *[row["q"] for row in result["motion"]["mixed"]["trace"]]]
            camera = Camera(level.model, level.scene)
            frames = np.asarray(jax.jit(camera.render)(jnp.array(poses, jnp.float32)))
            if len(np.unique(frames.reshape(-1, 3), axis=0)) < 2:
                raise ValueError("No visible geometry")
            image = out/"mixed.png"
            Image.fromarray(np.concatenate(frames, axis=1)).save(image)
            result["camera"] = dict(file=image.name, frames=len(frames), sha256=sha(image),
                                    changed=bool(np.any(frames[0] != frames[-1])))
    finally:
        diagnostics = result["diagnostics"] = jax_ffi.read_diagnostics(reset=True)
        result["solver_warnings"] = {k: v for k, v in diagnostics.items() if v and any(
            s in k for s in ("nonfinite", "mismatch", "overflow", "unsupported", "singular", "nonconv", "iteration_limit"))}
    result["sensitivity_checks"] = bool(result["sensitivities"] and not result["solver_warnings"]
        and all(row["agrees"] and row["disconnected_max"] < 1.e-6 for row in result["sensitivities"])
        and any(abs(row["adjoint"]) > .01 for row in result["sensitivities"]))
    result["limits"] = ["Role events are checked under perturbation. Full contact topology is unavailable here.",
                        "Short motion comparisons and one-decision sensitivities are diagnostic only."]


def prepare_build(level, info):
    """Validate and build from one plan in this isolated compile-only worker."""
    from playgrad.families import model_info_with_plan
    from scripts.precompile import ARCH, compile_plan

    if info["target"]["arch"] != ARCH:
        raise ValueError("Precompile target mismatch")
    current, plan = model_info_with_plan(level, ARCH)
    verify_signature(current, info)
    return compile_plan(level.level_id, plan, time.monotonic())


def verify_signature(current, info):
    if current["library_signature"] != info["library_signature"]:
        raise ValueError("The installed generator, constants or build flags differ from the package")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--physics-only", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tape-only", action="store_true", help="Capture the common native replay only")
    mode.add_argument("--cpu-check", action="store_true", help="Verify package + regenerate source hashes only")
    mode.add_argument("--precompile", action="store_true", help="Use nvcc inside the CPU-only candidate image build")
    args = parser.parse_args()
    began = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(requested_backend="codegen" if args.cpu_check else "nvcc" if args.precompile else "nabla_cuda",
                  actual_backend=None, completed=False)
    try:
        level, case, references, info = unpack(args.package)
        result.update(level=level.level_id, manifest_sha256=sha(args.package/"manifest.json"),
                      model=info)
        if args.tape_only:
            result["tape_only"] = True
        else:
            result.update(probe=case["probe"], h=case["h"], actions=case["actions"])
        if args.precompile:
            result.update(actual_backend="nvcc", library=prepare_build(level, info))
        else:
            verify_signature(model_info(level, info["target"]["arch"]), info)
            if args.cpu_check:
                result.update(actual_backend="codegen")
            else:
                evaluate(level, case, references, info, args.out, result, not args.physics_only, tape_only=args.tape_only)
        result["completed"] = True
    except Exception as exc:
        result["error"] = repr(exc)
        raise
    finally:
        result["seconds"] = time.monotonic()-began
        write(args.out/"family.json", result)


if __name__ == "__main__":
    main()
