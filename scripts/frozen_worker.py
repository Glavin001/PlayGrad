"""Evaluate a timed-out stock Kinetix run's complete saved EMA prefix. Inference only."""

import os
import sys
import time
from pathlib import Path

from playgrad.files import read, sha, write
from playgrad.supervisor import run
from scripts.official_nabla import (
    BATCH,
    PROTOCOL,
    REVISION,
    SHA,
    VERSION,
    package_check,
    require,
)

CHECK = "frozen-family"
TASKS = {
    "transfer-walker-001": "l/mjc_walker",
    "transfer-halfcheetah-001": "l/mjc_half_cheetah",
}


def cadence(files):
    """The full cadence includes a special final light actor after update 24400."""
    from scripts.boundary_replay import UPDATES

    actual = sorted(files)
    prefix = UPDATES[: len(actual)]
    require(
        2 <= len(actual) < len(UPDATES) and actual == [f"actor_{u:06d}.npz" for u in prefix],
        "expected contiguous partial EMA archive",
    )
    return list(prefix)


def validate(spec, actors):
    from nablapo.core.checkpoint import read_meta

    from scripts.family_feedback import select

    task = spec["task"]
    require(
        spec["check"] == CHECK
        and TASKS.get(spec["source"]) == task
        and spec["partial"] is True
        and spec["revision"] == REVISION
        and spec["version"] == "1.0.5"
        and spec["gpu"] == "L4"
        and spec["library"] == f"libdk_g1_sm_89_{spec['key']}.so",
        "unexpected frozen evaluation settings",
    )
    package_check("cheetah-run")
    require(
        sha(f"upstream/Kinetix/kinetix/levels/{task}.json")
        == spec["scene"]
        == read("locks/inventory.json")["level_files"][task + ".json"],
        "changed scene",
    )
    files = sorted((actors / "ckpt").iterdir())
    updates = cadence(p.name for p in files)
    require(
        updates == spec["updates"] and updates[-1] == spec["last_saved"], "incomplete saved cadence"
    )
    for path, u in zip(files, updates, strict=True):
        meta = read_meta(path)
        require(
            meta["update"] == u and meta["actor"] == "ema" and meta["env_steps"] == u * BATCH,
            "unexpected actor metadata",
        )
    policy = read(actors / "policy_spec.json")
    require(
        policy["task"]["env"] == task
        and policy["task"]["name"] == "playgrad_kinetix_engine"
        and policy["provenance"]["library_version"] == VERSION
        and policy["control"]["output"] == "clip"
        and policy["network"]["family"] == "mlp",
        "unexpected stock policy",
    )
    nominal = read(actors / "eval_bench_nominal.json")
    require(
        nominal["clips"] == [task]
        and nominal["protocol"]["sha256"] == SHA[PROTOCOL]
        and all(
            row["update"] == int(k) and row["episodes"] == nominal["protocol"]["envs"]
            for k, row in nominal["results"].items()
        ),
        "unexpected nominal results",
    )
    return select(nominal, updates, partial=True)


def verify_preflight(spec):
    info = read("preflight.json")
    files = read("bundle.json")["files"]
    require(
        info["status"] == "completed"
        and info["returncode"] == 0
        and info["finite"]
        and info["source"] == spec["source"]
        and info["updates"] == spec["updates"]
        and info["inputs"] == {k: v for k, v in files.items() if k != "preflight.json"}
        and all(sha(path) == expected for path, expected in files.items()),
        "preflight mismatch",
    )
    return info["selection"]


def worker(target, cpu=False):
    import jax

    from playgrad.levels import Level
    from scripts.boundary_replay import compiled_advance, device_engine, local_stepper
    from scripts.family_feedback import deploy

    start = time.monotonic()
    spec = read("official.json")
    require(
        os.environ["PLAYGRAD_CHECK"] == CHECK and os.environ["PLAYGRAD_ENGINE"] == "control",
        "wrong worker",
    )
    require(jax.default_backend() == ("cpu" if cpu else "gpu"), "unexpected JAX backend")
    chosen = validate(spec, Path("actors"))
    level = Level(spec["task"])
    updates = spec["updates"]
    if cpu:
        advance, diagnostics, runtime = local_stepper(level, len(updates))
    else:
        require(
            verify_preflight(spec) == chosen
            and jax.device_count() == 1
            and jax.devices()[0].device_kind == "NVIDIA L4",
            "unexpected runtime",
        )
        engine, diagnostics, runtime = device_engine(level, spec, False)
        advance = compiled_advance(engine, len(updates))
    out = target / "feedback"
    result = deploy(Path("actors"), level, advance, out, updates=updates)
    counts = diagnostics()
    if not cpu:
        require(counts["fwd_calls"] > 0 and counts["bwd_calls"] == 0, "unexpected inference path")
    require(
        result["selection"] == chosen and [r["update"] for r in result["rows"]] == updates,
        "partial selection drift",
    )
    result.update(
        runtime=runtime,
        diagnostics=counts,
        seconds=time.monotonic() - start,
        source=spec["source"],
        partial=True,
    )
    write(out / "result.json", result)
    write(
        target / "evaluation.json",
        {
            "check": CHECK,
            "source": spec["source"],
            "task": spec["task"],
            "partial": True,
            "last_saved": updates[-1],
            "updates": updates,
            "selection": chosen,
            "feedback_sha256": sha(out / "result.json"),
            "runtime": runtime,
            "inference_only": True,
        },
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cpu-child"] and len(sys.argv) == 3:
        worker(Path(sys.argv[2]), cpu=True)
    else:
        destination = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
        require(
            destination.parent == Path("/outputs") and destination.name not in ("", ".", ".."),
            "invalid job id",
        )
        if sys.argv[1:] == ["--child"]:
            worker(destination)
        else:
            require(len(sys.argv) == 1, "unexpected worker arguments")
            left = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
            run([sys.executable, __file__, "--child"], destination, min(600, left))
