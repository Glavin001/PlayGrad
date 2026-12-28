"""Nine corrected lorry camera frames at the archived poses. No dynamics or learner."""

import os
import sys
import time
from pathlib import Path

from playgrad.files import read, sha, write
from playgrad.supervisor import run


def require(ok, message):
    if not ok:
        raise ValueError(message)


def measure(dst, cpu):
    import jax
    import jax.numpy as jnp
    import nablaengine
    import numpy as np
    from PIL import Image

    from playgrad.engine import Camera
    from playgrad.levels import Level

    spec = read("official.json")
    require(
        spec["task"] == "l/h6_lorry"
        and spec["check"] == "sensor-replay"
        and spec["floor_last"] is True
        and spec["frames"] == 9
        and nablaengine.__version__ == "1.1.0",
        "incorrect replay",
    )
    require(
        sha("playgrad/engine.py") == spec["engine_py"]
        and sha("poses.npy") == spec["poses"]
        and sha("expected.npy") == spec["expected"]
        and sha("scene.json") == spec["scene"],
        "input drift",
    )
    level = Level(spec["task"], scene=read("scene.json"))
    poses = np.load("poses.npy", allow_pickle=False)
    expected = np.load("expected.npy", allow_pickle=False)
    require(
        poses.shape == (9, len(level.slots), 6)
        and poses.dtype == np.float32
        and np.isfinite(poses).all()
        and expected.shape == (9, 125, 125, 3)
        and expected.dtype == np.uint8,
        "invalid array",
    )
    np.testing.assert_array_equal(np.float32(level.reset()["q"]), poses[0, :, :3].ravel())
    require(jax.default_backend() == ("cpu" if cpu else "gpu"), "wrong device")
    if cpu:
        from scripts.sensor_alignment import host_cast, replay

        result = replay(level, poses, host_cast(), corrected=True)
    else:
        from unittest.mock import patch

        from nablaengine.sensors import raycore

        require(
            os.environ["PLAYGRAD_ENGINE"] == "candidate"
            and os.environ["PLAYGRAD_CHECK"] == spec["check"]
            and jax.devices()[0].device_kind == "NVIDIA L4",
            "unexpected GPU environment",
        )
        lib = raycore.cache_dir() / spec["library"]
        require(lib.is_file() and sha(lib) == spec["sha256"], "wrong ray kernel")
        # Fail on a missing cache entry instead of invoking NVCC on the device.
        with patch.object(raycore, "subprocess", None):
            require(raycore.build("sm_89", jax.ffi.include_dir()) == lib, "wrong compile key")
            camera = Camera(level.model, level.scene)
        result = np.asarray(jax.jit(camera.render)(jnp.asarray(poses[:, :, :3].reshape(9, -1))))
    require(
        result.shape == expected.shape and result.dtype == expected.dtype, "invalid sensor output"
    )
    path = dst / "mixed.png"
    Image.fromarray(np.concatenate(result, axis=1)).save(path)
    mismatch = (result != expected).any(-1).sum((1, 2))
    write(
        dst / "sensor.json",
        {
            "task": level.level_id,
            "engine": nablaengine.__version__,
            "device": jax.devices()[0].device_kind,
            "backend": "raycore_cpu" if cpu else "nabla_cuda",
            "frames": len(result),
            "poses": spec["poses"],
            "expected": spec["expected"],
            "sha256": sha(path),
            "pixel_errors": mismatch.tolist(),
            "goal_pixels": (result == [78, 154, 255]).all(-1).sum((1, 2)).tolist(),
        },
    )
    print(level.level_id, "pixels differing from CPU by frame", mismatch, flush=True)
    require(not mismatch.any(), "corrected sensor differs from CPU")
    write(dst / "evaluation.json", read(dst / "sensor.json"))


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 2 and args[0] == "--cpu":
        folder = Path(args[1])
        run([sys.executable, __file__, "--cpu-child", str(folder)], folder, 120)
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
            run([sys.executable, __file__, "--child"], folder, min(120, remaining))
