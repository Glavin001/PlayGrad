"""Exercise the stock bench builder up to its GPU boundary on Linux CPU."""

import importlib.metadata
import json
from pathlib import Path
from unittest.mock import patch

from scripts import official_nabla as bench

OUT = Path("reports/official/families/bench")


def audit():
    from tempfile import TemporaryDirectory

    import jax
    import mujoco
    import nablaengine
    import numpy as np
    from nablaengine import engines, jax_ffi
    from nablapo.config import resolve, write_record
    from nablapo.tasks.bench.task import BenchTask

    from scripts import bench_compile

    bench.require(jax.default_backend() == "cpu", "run only on CPU")
    bench.require(nablaengine.__version__ == "1.0.5", "wrong release engine")
    bench.require(mujoco.__version__ == "3.17.0", "wrong training MuJoCo")

    def capability(model):
        engines.require(model, [], None, "bench CPU audit")
        return {
            "engine": engines.name(model),
            "nq": model.nq,
            "nv": model.nv,
            "nu": model.nu,
            "timestep": model.opt.timestep,
            "pairs": model.npair,
            "integrator": mujoco.mjtIntegrator(model.opt.integrator).name,
        }

    def boundary(*, model, foot_pairs):
        bench.require(foot_pairs == [], "unexpected feet")
        return capability(model)

    out = {
        "nablaengine": nablaengine.__version__,
        "nablapo": bench.VERSION,
        "mujoco": mujoco.__version__,
        "dm_control": importlib.metadata.version("dm-control"),
        "jax": jax.__version__,
        "protocol_sha256": bench.SHA[bench.PROTOCOL],
        "config_sha256": bench.SHA[bench.CONFIG],
        "tasks": {},
    }
    for name in bench.FAMILY_TASKS:
        resolved, _ = bench.recipe(name)
        with TemporaryDirectory() as d:
            write_record(resolved, Path(d))
            toml = OUT / f"{name}.resolved.toml"
            toml.write_bytes((Path(d) / "config.resolved.toml").read_bytes())
            bench.require(resolve(toml).values == resolved.values, "TOML drift")
        with patch.object(bench_compile, "compile_model", lambda _, m: capability(m)):
            prepared = bench_compile.prepare(name)
        task = BenchTask(resolved.config.task)
        with patch.object(jax_ffi, "init", boundary):
            env = task.make_env()
        t = env.task
        bench.require(t.info == prepared, "different models at the compile and training boundaries")
        observation, goal = env.policy_obs(env.batch_reset(jax.random.PRNGKey(0), 2))
        bench.require(
            np.isfinite(observation).all()
            and observation.shape == (2, t.obs_dim)
            and goal.shape == (2, 0),
            "invalid policy input",
        )
        out["tasks"][name] = dict(
            **prepared,
            obs=t.obs_dim,
            substeps=t.n_sub,
            refine=t.refine,
            solver_iterations=t.iterations,
            notes=t.notes,
            control=task.policy_spec(env)["control"],
            recipe_sha256=bench.digest(toml),
            xml_sha256=bench.BRAX_SHA.get(bench.BRAX_ASSETS.get(name)),
        )
        print(name, t.obs_dim, t.nu, flush=True)
    return out


if __name__ == "__main__":
    (OUT / "cpu.json").write_text(json.dumps(audit(), indent=2, allow_nan=False) + "\n")
