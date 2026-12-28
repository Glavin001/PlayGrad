"""Isolated Half Cheetah contact-dispatch diagnostic using the unmodified window probes."""

import os
import subprocess
import sys
import time
from pathlib import Path

from playgrad.files import read, sha, write
from playgrad.supervisor import run
from scripts.official_nabla import require


def measure(name, target, cpu):
    import jax
    import numpy as np

    from playgrad.families import model_info
    from playgrad.windows import HORIZONS, SCALES
    from playgrad.windows import run as windows
    from scripts.half_cheetah_primitive import NAMES, STAGED, validate

    spec = read("official.json")
    require(
        name in NAMES and jax.default_backend() == ("cpu" if cpu else "gpu"), "incorrect runtime"
    )
    package = STAGED / name
    level, case, info = validate(package)
    require(
        level.level_id == name and model_info(level) == info,
        "generator, constants or source differ",
    )
    manifest = sha(package / "manifest.json")
    require(manifest == spec["models"][name]["manifest_sha256"], "changed diagnostic manifest")
    target.mkdir(parents=True, exist_ok=False)
    report = {
        "level": name,
        "manifest": manifest,
        "seed": 53421,
        "scales": SCALES,
        "n": 100,
        "horizons": HORIZONS,
        "variant": "nativeccd=disable",
        "library_signature": info["library_signature"],
    }
    if cpu:
        from scripts.windows import local

        report.update(backend="mujoco_cpu", finite_differences=local(level, case, 100))
    else:
        from nablaengine import jax_ffi

        from playgrad.engine import Engine
        from scripts.families_gpu import sensitivity

        engine = Engine(level.model, level.scene, case["reset"])
        require(
            engine.info["key"] == spec["key"]
            and not engine.info["built"]
            and engine.info["engine"] == "forest",
            "expected the offline box primitive",
        )
        jax_ffi.read_diagnostics(reset=True)
        single = sensitivity(engine, case)
        data, arrays = windows(engine, case)
        path = target / "references.npz"
        np.savez_compressed(path, **arrays)
        diagnostics = jax_ffi.read_diagnostics(reset=True)
        issues = {
            k: v
            for k, v in diagnostics.items()
            if v
            and any(
                w in k
                for w in (
                    "nonfinite",
                    "mismatch",
                    "overflow",
                    "unsupported",
                    "singular",
                    "nonconv",
                    "iteration_limit",
                )
            )
        }
        report.update(
            backend=engine.backend,
            windows=data,
            diagnostics=diagnostics,
            warnings=issues,
            cache_hit=True,
            key=engine.info["key"],
            sensitivities=single,
            arrays_sha256=sha(path),
        )
    write(target / "windows.json", report)


def worker(target, cpu):
    from scripts.half_cheetah_primitive import NAMES

    spec = read("official.json")
    require(spec["check"] == "box-windows" and spec["task"] == "half-cheetah", "incorrect package")
    if not cpu:
        require(
            os.environ["PLAYGRAD_CHECK"] == spec["check"]
            and os.environ["PLAYGRAD_ENGINE"] == "candidate",
            "incorrect device runtime",
        )
        ((library, digest),) = spec["libraries"].items()
        require(sha(Path(os.environ["DK_CACHE_DIR"]) / library) == digest, "wrong offline build")
    results = {}
    for name in NAMES:
        out = target / "levels" / name
        subprocess.run(
            [sys.executable, __file__, "--model", name, str(out), "cpu" if cpu else "cuda"],
            check=True,
            timeout=220,
        )
        data = read(out / "windows.json")
        require(
            data["level"] == name and data["backend"] == ("mujoco_cpu" if cpu else "nabla_cuda"),
            "wrong model",
        )
        if cpu:
            table = data["finite_differences"]["selected_velocity_1"]
        else:
            require(
                data["key"] == spec["key"] and sha(out / "references.npz") == data["arrays_sha256"],
                "wrong trace",
            )
            table = data["windows"]["selected_velocity_1"]["by_binding"]
        results[name] = {
            "report": sha(out / "windows.json"),
            "stable_first": sum(r["stable"] for r in table.values()),
            "switch_first": sum(r["switches"] for r in table.values()),
            "warnings": data.get("warnings", {}),
        }
        print(name, results[name], flush=True)
    write(
        target / "evaluation.json",
        {"cpu_preflight": cpu, "variant": "nativeccd=disable", "results": results},
    )


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) == 4 and args[0] == "--model":
        measure(args[1], Path(args[2]), args[3] == "cpu")
    elif len(args) == 2 and args[0] == "--cpu":
        dst = Path(args[1])
        dst.mkdir(parents=True)
        worker(dst, True)
    else:
        out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
        require(out.parent == Path("/outputs") and out.name not in ("", ".", ".."), "bad run id")
        if args == ["--child"]:
            worker(out, False)
        else:
            require(not args, "unexpected arguments")
            left = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
            run([sys.executable, __file__, "--child"], out, min(600, left))
