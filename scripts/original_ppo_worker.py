"""Jax2D control. Never import or initialize NablaEngine in this worker."""
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from playgrad.files import read, sha, write
from playgrad.supervisor import run as supervise
from scripts.native_ppo_worker import TASKS, activate, validate
from scripts.official_nabla import BATCH, UPDATES, require


def work(out=None):
    spec = read("official.json")
    cfg = read("expected.json")
    steps = cfg["num_train_envs"] * cfg["num_steps"]
    stop = BATCH * UPDATES // steps
    require(spec["check"] == "kinetix-jax2d-prefix" and spec["task"] in TASKS
            and spec["updates"] == stop == 762 and spec["decisions"] == stop*steps
            and spec["seed"] == 0 and spec["schedule_updates"] == cfg["num_updates"] == 81920
            and sha("upstream/Kinetix/kinetix/levels/" + spec["task"] + ".json") == spec["scene"]
            and sha("runtime.zip") == spec["runtime_sha256"], "Wrong original Kinetix sources")
    os.environ.update(WANDB_MODE="disabled",MPLBACKEND="Agg",SDL_VIDEODRIVER="dummy")
    with TemporaryDirectory() as tmp:
        activate(tmp,spec)
        runtime = Path(tmp)/"original"
        with ZipFile("runtime.zip") as z:
            require(len(set(z.namelist())) == len(z.filelist)
                    and sum(p.file_size for p in z.filelist) <= 1024**3
                    and all(not Path(s).is_absolute() and ".." not in Path(s).parts
                            and not s.endswith(".pth") for s in z.namelist()), "Bundle mismatch")
            z.extractall(runtime)
        # The 0.9.0 wheel uses a namespace package. An inherited regular
        # jax_cuda12_plugin package would win even at the end of sys.path.
        # Scope both namespaces to these isolated, hash-verified wheels.
        for module in ("jax_cuda12_plugin","jax_plugins"):
            (runtime/module/"__init__.py").touch(exist_ok=False)
        sys.path.insert(sys.path.index(tmp),str(runtime))
        import jax
        from importlib.metadata import version
        from jax_cuda12_plugin import version as cuda_version
        from jax_plugins.xla_cuda12 import version as pjrt_version
        require(version("jax-cuda12-pjrt") == version("jax-cuda12-plugin") ==
                cuda_version.__version__ == pjrt_version._version == "0.9.0" and
                all(Path(m.__file__).is_relative_to(runtime) for m in (cuda_version,pjrt_version)),
                "Mismatched CUDA plugin origin")
        import jaxlib
        import optax
        from experiments import ppo
        from reference.kinetix_family_ppo import make_config
        from reference.kinetix_family_update import initialize, run

        require(jax.__version__ == jaxlib.__version__ == "0.9.0" and optax.__version__ == "0.2.9"
                and all(Path(m.__file__).is_relative_to(runtime) for m in (jax,jaxlib,optax))
                and sha(ppo.__file__) == spec["trainer_sha256"], "Original runtime mismatch")
        effective = validate(make_config(spec["task"])[0])
        require("nablaengine" not in sys.modules, "Original solver only")
        if out is None:
            require(jax.default_backend() == "cpu", "CPU preflight")
            print("Original JAX",jax.__version__,"Optax",optax.__version__,effective,flush=True)
            return
        require(jax.default_backend() == "gpu" and jax.device_count() == 1 and
                jax.devices()[0].device_kind == "NVIDIA L4" and os.environ["PLAYGRAD_CHECK"] == spec["check"],
                "Unexpected NVIDIA device")
        write(out/"effective.json",effective)
        step, state, trainer = initialize(spec["task"],"matched")
        require(validate(trainer) == effective, "Changed original PPO settings")
        result = run(step,state,trainer,out,stop=stop,
                     deadline=float(os.environ["PLAYGRAD_DEADLINE"])-60)
        actual = result["completed_updates"]
        require("nablaengine" not in sys.modules and result["rng_verified"],"Unverified reference")
        write(out/"evaluation.json",dict(check=spec["check"],task=spec["task"],backend="jax2d",
              platform=jax.devices()[0].device_kind,updates=actual,decisions=actual*steps,
              optimizer_steps=result["checkpoints"][-1]["optimizer_steps"],
              update_sha256=sha(out/"update.json"),effective_sha256=sha(out/"effective.json")))


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        work()
    else:
        root = Path("/outputs")/os.environ["PLAYGRAD_RUN_ID"]
        require(root.parent == Path("/outputs") and root.name not in ("",".",".."),"Invalid run ID")
        if sys.argv[1:] == ["--child"]:
            work(root)
        elif not sys.argv[1:]:
            left = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
            supervise([sys.executable,__file__,"--child"],root,min(600,left))
        else:
            raise ValueError("Unknown arguments")
