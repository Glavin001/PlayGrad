"""One local worker process. No scheduler, provider API or cloud credentials."""
import argparse
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from playgrad.engine import Engine, Camera, check_codegen, load_case, require_cuda, require_sphere_rays
from playgrad.files import read, sha, write


def probe(case, probes, out, report, render):
    require_cuda()
    import nablaengine
    from nablaengine import jax_ffi

    report.update(engine=nablaengine.__version__, device=jax.devices()[0].device_kind,
                  render={"status": "pending" if render else "deferred"})
    if render:
        require_sphere_rays()
    sim = Engine(*case)
    report["build"] = {k: sim.info[k] for k in ("arch", "engine", "built", "maxcon", "nefc")}
    jax_ffi.read_diagnostics(reset=True)
    smooth = probes["smooth"]
    binding, a = smooth["binding"], smooth["strength"]
    if sim.scene["static_env_params"]["frame_skip"] != smooth["substeps"]:
        raise ValueError("probe frame skip mismatch")

    @jax.jit
    def advance(strength):
        n, = strength.shape
        action = jnp.zeros((n, 6)).at[:, binding].set(strength)
        return sim.step(sim.reset(n), action)

    # Independent rows should reproduce the single-world forward and reverse passes.
    gradient = jax.jit(jax.grad(lambda x: advance(x).q[:, 0].sum()))
    single = jnp.array([a])
    h = .01
    batch = jnp.array([a-h, a, a+h, a])
    s, b = advance(single), advance(batch)
    g1, gb = gradient(single), gradient(batch)
    fd = float((b.q[2, 0]-b.q[0, 0])/(2*h))
    if not all(np.isfinite(np.asarray(x)).all() for x in (*s, *b, g1, gb, fd)):
        report["diagnostics"] = jax_ffi.read_diagnostics(reset=True)
        raise ValueError("Non-finite state or gradient during smooth probe")
    report["smooth"] = dict(grad=float(g1[0]), finite_difference=fd, h=h,
                            expected=smooth["dx_da"], batch_grad=gb.tolist(), q=s.q[0].tolist())
    for reference, batched in zip(s, b):
        np.testing.assert_allclose(batched[1::2], np.repeat(reference, 2, axis=0), atol=1e-5,
                                   rtol=1e-5, equal_nan=False)
    np.testing.assert_allclose(gb, float(g1[0]), atol=1e-5, equal_nan=False)
    np.testing.assert_allclose(g1, smooth["dx_da"], atol=1e-5)
    np.testing.assert_allclose(fd, smooth["dx_da"], atol=1e-4)
    np.testing.assert_allclose(s.q[0, 0], sim.initial["q"][0] + a * smooth["dx_da"], atol=1e-5)

    contact = probes["contact"]
    action = jnp.asarray([contact["action"]], jnp.float32)
    step = jax.jit(sim.step)
    state = sim.reset(1)
    for _ in range(contact["decision"]):
        state = step(state, action)
        if int(state.event[0]):
            break
    report["diagnostics"] = jax_ffi.read_diagnostics(reset=True)
    if not all(np.isfinite(np.asarray(x)).all() for x in state):
        raise ValueError("Non-finite state during contact replay")
    report["contact"] = dict(decision=int(state.step[0]), event=int(state.event[0]),
                             q=state.q[0].tolist(), score=float(state.score[0]))
    if any(report["contact"][key] != contact[key] for key in ("decision", "event")):
        raise ValueError("first contact outcome or decision differs from fixture")
    for key, value in report["diagnostics"].items():
        if value and any(f in key for f in ("overflow", "nonfinite", "unsupported", "mismatch", "singular")):
            raise ValueError(f"NablaEngine diagnostic {key}={value}")

    report["physics_passed"] = True
    if render:
        from playgrad.probes import development
        report["development"] = development(sim, "fixtures")
        write(out, report)
        if not report["development"]["smooth_gate"] or not report["development"]["actor_input_finite"]:
            raise ValueError("Smooth physics probes failed, check per-horizon and per-step results")
        from PIL import Image
        camera = Camera(sim.model, sim.scene)
        frames = np.asarray(jax.jit(camera.render)(jnp.concatenate([s.q, state.q])))
        if len(np.unique(frames[0].reshape(-1, 3), axis=0)) != 5 or np.array_equal(*frames):
            raise ValueError("Expected background, walls, three body roles and changing poses")
        path = out.with_suffix(".png")
        Image.fromarray(np.concatenate(frames, axis=1)).save(path)
        report["render"] = dict(status="passed", file=path.name, sha256=sha(path),
                                backend="nablaengine.sensors.jax_rays")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=Path("fixtures"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-check", action="store_true")
    parser.add_argument("--physics-only", action="store_true")
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    report = dict(mode="codegen" if args.cpu_check else "nabla_cuda", passed=False)
    try:
        case = load_case(args.fixtures)
        report["model_sha256"] = sha(args.fixtures / "h4.xml")
        if args.cpu_check:
            report.update(check_codegen(case[0]))
        else:
            probe(case, read(args.fixtures / "probes.json"), args.out, report, not args.physics_only)
        report["passed"] = True
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        report["seconds"] = time.monotonic() - start
        write(args.out, report)


if __name__ == "__main__":
    main()
