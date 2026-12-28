"""Run one edge model in a fresh process. No provider or scheduling code."""
import argparse
import hashlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.edge import BRANCHES, Edge, FRICTIONS, HORIZON, LEDGE, PROBE, PULSE, RADIUS, STARTS, TOP, action
from playgrad.engine import Camera, Engine, check_codegen, require_cuda
from playgrad.files import write
from playgrad.levels import Level


def simulate(engine, pushes, steps):
    def advance(state, index):
        command = action(jnp.where(index < PULSE, pushes, 0.), jnp)
        updated = engine.step(state, command)
        # Engine event contains Kinetix color contact information only.
        return updated, (updated.q, updated.event)

    _, (poses, touch) = jax.lax.scan(advance, engine.reset(pushes.shape[0]), jnp.arange(steps))
    return poses, touch


def check(level):
    return dict(model_sha256=hashlib.sha256(level.xml.encode()).hexdigest(),
                start=level.start, friction=level.friction, codegen=check_codegen(level.model))


def run(level, render=None):
    require_cuda()
    from nablaengine import jax_ffi
    # The engine validates the underlying Level state. The edge task reads only the raw poses.
    engine = Engine(level.model, level.scene, Level.reset(level))
    jax_ffi.read_diagnostics(reset=True)
    strengths = jnp.array(list(BRANCHES.values()), jnp.float32)
    full = jax.jit(lambda x: simulate(engine, x, HORIZON))
    poses, _ = full(strengths)
    swapped, _ = full(strengths[::-1])
    np.testing.assert_allclose(poses, swapped[:, ::-1], rtol=1e-5, atol=1e-5, equal_nan=False)

    def probe(u):
        frames, touch = simulate(engine, u, PROBE)
        return LEDGE-frames[-1, :, 3], touch

    forward = jax.jit(probe)
    grad = jax.jit(jax.grad(lambda u: probe(u)[0].sum()))(strengths)
    gap, contacts = forward(strengths)
    slopes, changed = [], []
    for h in (.01, .003, .001):
        lower, below = forward(strengths-h)
        upper, above = forward(strengths+h)
        slopes.append(np.asarray((upper-lower)/(2*h)))
        changed.append(np.asarray(((contacts != below) | (contacts != above)).any(axis=0)))
    if not all(np.isfinite(np.asarray(x)).all() for x in (poses, gap, grad, *slopes)):
        raise FloatingPointError("nonfinite trajectory or sensitivity")
    result = {}
    for k, name in enumerate(BRANCHES):
        x = np.asarray(poses[:, k, 3])
        y = np.asarray(poses[:, k, 4])
        crossings = np.flatnonzero(x >= LEDGE)
        crossing = int(crossings[0]+1) if len(crossings) else None
        dropped = bool(crossing and np.any(y[crossing-1:]+RADIUS < TOP))
        expected = level.start == "rolling" or (level.start != "blocked" and name == "strong")
        stable = next((i for i in range(2) if not (changed[i][k] or changed[i+1][k]) and
                       abs(slopes[i][k]-slopes[i+1][k]) <= .001+.05*abs(slopes[i][k])), None)
        checked = (stable is not None and (crossing is None or crossing > PROBE)
                   and abs(grad[k]-slopes[stable][k]) <= .001+.05*abs(slopes[stable][k]))
        result[name] = dict(crossing=crossing, discontinuity_at=crossing, dropped=dropped,
                            outcome_correct=(crossing is not None) == dropped == expected,
                            sensitivity=float(grad[k]), gap=float(gap[k]),
                            finite_differences=[float(x[k]) for x in slopes],
                            touch_changes=[bool(x[k]) for x in changed], derivative_agrees=bool(checked))
    diagnostics = jax_ffi.read_diagnostics(reset=True)
    if render:
        from PIL import Image
        camera = Camera(level.model, level.scene, size=256)
        images = np.asarray(jax.jit(camera.render)(poses[PROBE-1]))
        Image.fromarray(np.concatenate(images, axis=1)).save(render)
    return dict(backend="nabla_cuda", branches=result, diagnostics=diagnostics,
                all_outcomes=all(row["outcome_correct"] for row in result.values()),
                permutation=True, h=[.01, .003, .001],
                caveat="Touch changes track role contacts only. Full contact topology and solver convergence need review.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", choices=STARTS, default="stationary")
    parser.add_argument("--friction", choices=FRICTIONS, default="low")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cpu-check", action="store_true")
    mode.add_argument("--precompile", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/edge-gpu"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    level = Edge(args.start, args.friction)
    data = check(level)
    if args.precompile:
        from scripts.precompile import compile_model
        data["library"] = compile_model(f"{args.start}-{args.friction}", level.model)
    elif not args.cpu_check:
        data.update(run(level, args.out/"frames.png" if args.render else None))
    write(args.out/"edge-gpu.json", data)
    print(data)
