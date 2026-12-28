"""Compare root-split level batches and a no-op filter with pinned Kinetix."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from playgrad.files import sha, write
from playgrad.procedural.coverage import raw
from playgrad.procedural.partition import seed_for

ROOT_SEED = seed_for("s", "dev", 201020)
N = 8
CASES = (("list", 0), ("list", 2), ("random", 0))
OUT = Path("reports/procedural-batches.json")


def native(positive):
    import jax
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.environment.ued import ued

    from playgrad.procedural.worker import pack

    p, f = ued.EnvParams(), ued.static_env_params_from_size("s")
    env = make_kinetix_env(
        ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, p, f
    )
    rows = []
    for mode, steps in CASES:
        config = {
            "train_level_mode": mode,
            "train_levels_list": ["s/h4_thrust_aim", positive],
            "filter_levels": bool(steps),
            "level_filter_sample_ratio": 2,
            "env_size_name": "s",
            "level_filter_n_steps": steps,
        }
        sample = ued.make_reset_fn_from_config(config, p, f)
        reset = ued.make_vmapped_filtered_level_sampler(
            sample, p, f, config, env, return_rngs=True
        )
        scenes, rngs = reset(jax.random.PRNGKey(ROOT_SEED), N)
        hashes = [
            raw(pack(jax.tree.map(lambda x, i=i: x[i], scenes), p, f)) for i in range(N)
        ]
        rows.append({"level_rngs": rngs.tolist(), "hashes": hashes})
    print(json.dumps(rows))


def run():
    from playgrad.physics import load
    from playgrad.procedural.authored import to_native
    from playgrad.procedural.session import Session

    positive = load()
    state = positive["env_state"]
    state["circle"][1]["position"] = list(state["polygon"][4]["position"])
    positive = to_native(positive)
    with tempfile.TemporaryDirectory() as root:
        fixture = Path(root) / "touch.json"
        write(fixture, positive)
        command = [".venv-kinetix/bin/python", __file__, "--native", str(fixture)]
        original = json.loads(
            subprocess.check_output(
                command,
                text=True,
                env=dict(os.environ, PYTHONPATH=f"{Path.cwd()}:/work/upstream/Kinetix"),
            )
        )
    rows = []
    with Session() as session:
        for (mode, steps), ref in zip(CASES, original, strict=True):
            log = {}
            scenes = session.sample(
                mode,
                size="s",
                seed=ROOT_SEED,
                count=N,
                split_root=True,
                filter_steps=steps,
                ratio=2,
                log=log,
                levels=["s/h4_thrust_aim", positive] if mode == "list" else [],
            )
            current = {
                "level_rngs": log["level_rngs"],
                "hashes": [raw(s) for s in scenes],
            }
            same = {
                k: sum(a == b for a, b in zip(v, ref[k], strict=True))
                for k, v in current.items()
            }
            rows.append(
                {
                    "mode": mode,
                    "filter_steps": steps,
                    "original": ref,
                    "port": current,
                    "selected": log["selected"],
                    "candidates": log["candidates"],
                    "matches": same,
                }
            )
    report = {
        "seed": ROOT_SEED,
        "count": N,
        "ratio": 2,
        "source_lock": sha("locks/sources.txt"),
        "worker": sha("playgrad/procedural/worker.py"),
        "api": sha("playgrad/procedural/__init__.py"),
        "cases": rows,
    }
    write(OUT, report)
    print([r["matches"] for r in rows])


if __name__ == "__main__":
    if "--native" in sys.argv:
        native(sys.argv[-1])
    else:
        run()
