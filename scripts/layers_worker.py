"""Render all 666 recorded camera poses in one process. No simulation or training."""

import hashlib
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from playgrad.files import read, sha, write
from playgrad.supervisor import run


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cache_key(spec, cpu):
    """Resolve the pinned candidate ray binary without ever invoking nvcc."""
    import jax
    from nablaengine import cuda
    from nablaengine.sensors import raycore

    lib = raycore.cache_dir() / spec["library"]
    require(
        lib.is_file() and not lib.is_symlink() and sha(lib) == spec["sha256"],
        "wrong ray kernel",
    )
    with ExitStack() as stack:
        stack.enter_context(patch.object(raycore, "subprocess", None))
        if cpu:
            # The ARM dev container does not have the CUDA image's compiler or JAX headers.
            stack.enter_context(patch.object(cuda, "nvcc", return_value="/usr/local/cuda/bin/nvcc"))
            include = "/opt/playgrad/lib/python3.12/site-packages/jaxlib/include"
        else:
            include = jax.ffi.include_dir()
        require(raycore.build("sm_89", include) == lib, "wrong candidate compile key")
    return sha(lib)


def measure(dst, cpu):
    import jax
    import jax.numpy as jnp
    import nablaengine
    import numpy as np
    from nablaengine.sensors import jax_rays, raycore

    from playgrad import engine
    from playgrad.levels import Level

    spec = read("official.json")
    require(
        spec["task"] == "kinetix-74"
        and spec["check"] == "sensor-layers"
        and spec["source_layers"] is True
        and spec["frames"] == 666
        and nablaengine.__version__ == "1.1.0",
        "incorrect replay",
    )
    require(
        sha("playgrad/engine.py") == spec["engine_py"]
        and sha("poses.npz") == spec["poses"]
        and sha("scenes.json") == spec["scenes"],
        "input drift",
    )
    require(jax.default_backend() == ("cpu" if cpu else "gpu"), "wrong device")
    if not cpu:
        require(
            os.environ["PLAYGRAD_ENGINE"] == "candidate"
            and os.environ["PLAYGRAD_CHECK"] == spec["check"]
            and jax.devices()[0].device_kind == "NVIDIA L4",
            "unexpected GPU environment",
        )
    cache = cache_key(spec, cpu)
    scenes = read("scenes.json")
    results = {}
    with np.load("poses.npz", allow_pickle=False) as inputs, ExitStack() as stack:
        require(
            len(scenes) == len(inputs.files) == 74
            and set(scenes) == set(spec["archives"]) == set(spec["expected"]) == set(inputs.files),
            "incomplete replay",
        )
        if cpu:
            from scripts.sensor_alignment import host_cast

            stack.enter_context(patch.object(engine, "require_cuda"))
            stack.enter_context(patch.object(jax_rays, "setup"))
            stack.enter_context(patch.object(jax_rays, "cast", host_cast()))
        else:
            stack.enter_context(patch.object(raycore, "subprocess", None))
        # Batch all nine frames per level. Reuse JAX's per-shape primitive caches
        # across levels, avoiding a separately specialized jit for every scene.
        levels = [Level(name, scene=scene) for name, scene in scenes.items()]
        for idx, level in enumerate(sorted(levels, key=lambda l: l.model.ngeom), 1):
            name = level.level_id
            poses = inputs[name]
            require(
                poses.shape == (9, len(level.slots), 6)
                and poses.dtype == np.float32
                and np.isfinite(poses).all(),
                "invalid pose",
            )
            np.testing.assert_array_equal(np.float32(level.reset()["q"]), poses[0, :, :3].ravel())
            camera = engine.Camera(level.model, level.scene, source_layers=True)
            result = np.asarray(camera.render(jnp.asarray(poses[:, :, :3].reshape(9, -1))))
            require(
                result.shape == (9, 125, 125, 3) and result.dtype == np.uint8,
                "invalid sensor output",
            )
            results[name] = result
            if idx % 10 == 0 or idx == len(levels):
                print("rendered", idx * 9, "poses", flush=True)

    path = dst / "frames.npz"
    np.savez_compressed(path, **results)
    rgb = {name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in results.items()}
    differences = sorted(name for name in rgb if rgb[name] != spec["expected"][name])
    # A device precision difference is an observation for the subsequent
    # landmark comparison. Always publish the full RGB evidence.
    write(
        dst / "evaluation.json",
        {
            "backend": "raycore_cpu" if cpu else "nabla_cuda",
            "device": jax.devices()[0].device_kind,
            "engine": nablaengine.__version__,
            "frames": sum(map(len, results.values())),
            "source_layers": True,
            "rgb": rgb,
            "frames_sha256": sha(path),
            "poses": spec["poses"],
            "cache": cache,
            "official": sha("official.json"),
            "worker": sha(__file__),
            "engine_py": sha("playgrad/engine.py"),
            "different_from_cpu": differences,
        },
    )
    print("levels differing from CPU", differences, flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--cpu":
        folder = Path(args[1])
        run([sys.executable, __file__, "--cpu-child", str(folder)], folder, 240)
    elif len(args) == 2 and args[0] == "--cpu-child":
        measure(Path(args[1]), True)
    else:
        folder = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
        require(
            folder.parent == Path("/outputs") and folder.name not in ("", ".", ".."), "invalid run"
        )
        if args == ["--child"]:
            measure(folder, False)
        else:
            require(not args, "unexpected arguments")
            remaining = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
            run([sys.executable, __file__, "--child"], folder, min(240, remaining))
