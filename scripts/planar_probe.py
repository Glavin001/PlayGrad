"""One bounded MJCF + planar constraint probe. CPU emulation is diagnostic only."""
import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.engine import Camera
from playgrad.families import inputs, model_info, PROBE, STEPS, unpack
from playgrad.files import read, sha, write
from playgrad.planar import PlanarLevel
from playgrad.planar_engine import PlanarEngine, PlanarStepper


def diagnostic(level):
    """Closed-form free step for local VJP plumbing only. Validate against actual mj_step."""
    inv = []
    for b in level.moving:
        mass = 1 / b["inverse_mass"]
        inv.extend((1/(mass+2e-8), 1/(mass+1e-8), b["inverse_inertia"]))
    gravity = jnp.tile(jnp.float32([*level.layout.gravity, 0.]), len(level.moving))
    dt = level.params["dt"]

    def tick(q, v, warm, ctrl):
        acceleration = gravity + ctrl*jnp.float32(inv)
        speed = v + dt*acceleration
        return q + dt*speed, speed, acceleration

    return PlanarStepper(level, tick)


def derivative(engine):
    level = engine.level
    active = inputs(level)[0]
    command = np.array(PROBE, np.float32)
    pairs = [(i, h) for i in active for h in STEPS]
    offsets = np.array([np.eye(6)[i]*h for i, h in pairs], np.float32)
    probes = np.vstack([command, command+offsets, command-offsets])
    # One fixed scalar projection per world. No reward, implicit score or privileged observations.
    direction = jnp.float32(np.random.default_rng(613).normal(size=level.model.nv))

    def objective(u):
        after, contacts = engine.trace_step(engine.reset(len(u)), u)
        y = after.v @ direction
        return y.sum(), (y, contacts, after.event, after.v)

    (_, aux), grads = jax.jit(jax.value_and_grad(objective, has_aux=True))(jnp.float32(probes))
    y, contacts, events, speed = map(np.asarray, aux)
    grads = np.asarray(grads)
    if not all(np.isfinite(x).all() for x in (grads, y, speed)):
        raise FloatingPointError("Nonfinite projection or VJP")
    rows = []
    for index, (i, h) in enumerate(pairs, 1):
        other = index+len(pairs)
        stable = np.array_equal(contacts[index], contacts[0]) and np.array_equal(contacts[other], contacts[0])
        fd = float((y[index]-y[other])/(2*h))
        grad = float(grads[0, i])
        rows.append(dict(binding=i, epsilon=h, centered=fd, reverse=grad, same_pairs=stable,
                         absolute_error=abs(fd-grad), same_event=bool(events[index] == events[other] == events[0])))
    disconnected = sorted(set(range(6))-set(active))
    return dict(rows=rows, active=active, disconnected_peak=float(abs(grads[:, disconnected]).max(initial=0.)),
                objective="random projection of velocity at decision one, seed 613",
                limits="Stable pairs do not rule out friction, closest-face or joint-limit branch changes.")


def rollout(engine, out, render):
    level = engine.level
    commands = np.float32([PROBE, [0.]*6, [-.4, .5, -.35, .3, .8, .25]])
    state = engine.reset(len(commands))
    run = jax.jit(engine.step)
    worlds = [level.reset() for _ in commands]
    poses = [np.asarray(state.q[0])]
    peak = np.zeros(4)
    event_misses = 0
    q, v, events, rewards = [], [], [], []
    for _ in range(8):
        nxt = run(state, jnp.asarray(commands))
        permuted = run(jax.tree.map(lambda x: x[::-1], state), jnp.asarray(commands[::-1]))
        for a, b in zip(nxt, permuted, strict=True):
            np.testing.assert_allclose(a, b[::-1], atol=2e-6, rtol=2e-6)
            if not np.isfinite(a).all():
                raise FloatingPointError("Nonfinite batched replay")
        for i, (world, action) in enumerate(zip(worlds, commands, strict=True)):
            if world["terminated"] or world["truncated"]:
                continue
            step = worlds[i] = level.step(world, action)
            diff = [float(np.max(abs(np.asarray(getattr(nxt, key)[i])-step[key])))
                    for key in ("q", "v", "reward", "score")]
            peak = np.maximum(peak, diff)
            event_misses += int(step["event"] != int(nxt.event[i]))
        poses.append(np.asarray(nxt.q[0]))
        q.append(np.asarray(nxt.q))
        v.append(np.asarray(nxt.v))
        events.append(np.asarray(nxt.event))
        rewards.append(np.asarray(nxt.reward))
        state = nxt
    np.savez_compressed(out/"trace.npz", commands=commands, q=q, v=v, event=events, reward=rewards)
    row = dict(peak=dict(zip(("q", "v", "reward", "score"), peak.tolist())), permutation=True,
               event_misses=event_misses, steps=8, worlds=len(commands), trace=sha(out/"trace.npz"))
    if render:
        from PIL import Image
        camera = Camera(level.model, level.scene)
        frames = np.asarray(jax.jit(camera.render)(jnp.asarray(poses)))
        Image.fromarray(np.concatenate(frames, axis=1)).save(out/"camera.png")
        row.update(rgb=sha(out/"camera.png"), colors=len(np.unique(frames.reshape(-1, 3), axis=0)),
                   changed=bool(np.any(frames[0] != frames[-1])))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name")
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    package = Path("runs/families")/args.name
    _, case, _, _ = unpack(package)
    level = PlanarLevel(args.name, scene=case["scene"])
    staged = read(Path("runs/planar")/args.name/"manifest.json")
    if (staged["original"] != sha(package/"manifest.json") or
            model_info(level)["library_signature"] != staged["info"]["library_signature"]):
        raise ValueError("Unexpected model signature")
    start = time.monotonic()
    record = dict(level=args.name, signature=staged["info"]["library_signature"],
                  device=jax.devices()[0].device_kind)
    if args.cuda:
        from nablaengine import jax_ffi
        engine = PlanarEngine(level)
        record.update(backend=engine.backend, build={k: engine.info[k] for k in ("arch", "built", "engine", "key")})
        jax_ffi.read_diagnostics(reset=True)
    else:
        engine = diagnostic(level)
        record["backend"] = "cpu_free_step_numerical_diagnostic"
    record["motion"] = rollout(engine, args.out, args.cuda)
    write(args.out/"partial.json", record)
    record["derivative"] = derivative(engine)
    if args.cuda:
        record["diagnostics"] = jax_ffi.read_diagnostics(reset=True)
    record["seconds"] = time.monotonic()-start
    write(args.out/"probe.json", record)
    print(args.name, record["motion"], record["derivative"]["rows"][:3], flush=True)


if __name__ == "__main__":
    main()
