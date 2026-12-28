"""Isolated native first-update or prefix worker for the existing offline Kinetix PPO bundle."""

import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from playgrad.files import read, sha, write
from playgrad.supervisor import run as supervise


TASKS = ("l/h4_cartpole", "l/mjc_hopper", "l/mjc_walker", "l/mjc_half_cheetah")


def activate(path, spec):
    if (
        spec["overlay_sha256"] != sha("ppo.zip")
        or spec["lock_sha256"] != sha("locks/kinetix-ppo-extra.txt")
        or spec["expected_sha256"] != sha("expected.json")
    ):
        raise ValueError("Changed supplement or reference configuration")
    with ZipFile("ppo.zip") as archive:
        members = archive.infolist()
        if (
            len(members) != len(set(archive.namelist()))
            or sum(x.file_size for x in members) > 1024**3
            or any(
                Path(x.filename).is_absolute()
                or ".." in Path(x.filename).parts
                or Path(x.filename).parts[0]
                in (
                    "jax",
                    "jaxlib",
                    "nablapo",
                    "nablaengine",
                    "mujoco",
                    "numpy",
                    "optax",
                )
                or x.filename.endswith(".pth")
                for x in members
            )
        ):
            raise ValueError("Invalid additional dependency files")
        archive.extractall(path)
    # The host image can inject SDK dependencies outside the CUDA lock.
    # In particular its Pydantic 1.x is incompatible with this W&B import.
    # The supplement excludes every CUDA pin. Keep stdlib first, process no
    # .pth files and prefer the verified extras over inherited SDK packages.
    sys.path.insert(0, str(Path("upstream/Kinetix").resolve()))
    site = next(
        (
            i
            for i, item in enumerate(sys.path)
            if Path(item).name in ("site-packages", "dist-packages")
        ),
        len(sys.path),
    )
    sys.path.insert(site, str(path))


def validate(cfg):
    normalized = json.loads(
        json.dumps(
            {k: v for k, v in cfg.items() if k not in ("log_save_path", "random_hash")},
            default=str,
        )
    )
    expected = read("expected.json")
    diff = [
        k
        for k in set(normalized) | set(expected)
        if k not in expected or k not in normalized or normalized[k] != expected[k]
    ]
    if diff:
        raise ValueError("Resolved PPO settings changed: " + ", ".join(sorted(diff)))
    keys = (
        "seed",
        "num_steps",
        "num_train_envs",
        "total_timesteps",
        "num_minibatches",
        "update_epochs",
        "lr",
        "gamma",
        "clip_eps",
        "vf_coef",
        "ent_coef",
        "gae_lambda",
        "max_grad_norm",
        "anneal_lr",
        "warmup_lr",
        "rms_norm",
        "actor_width",
        "actor_depth",
        "critic_width",
        "critic_depth",
        "activation",
        "recurrent_model",
        "action_type_str",
        "observation_type_str",
        "dense_reward_scale",
        "frame_skip",
        "num_updates",
    )
    return {k: normalized[k] for k in keys}


def work(target=None):
    spec = read("official.json")
    from scripts.official_nabla import BATCH, UPDATES

    prefix = spec["check"] == "kinetix-ppo-prefix"
    config = read("expected.json")
    batch = config["num_steps"] * config["num_train_envs"]
    stop = UPDATES * BATCH // batch if prefix else 1
    if (
        spec["check"] not in ("kinetix-ppo-first", "kinetix-ppo-prefix")
        or spec["task"] not in TASKS
        or spec["updates"] != stop
        or spec["decisions"] != stop * batch
        or (prefix and (stop != 762 or config["eval_freq"] != 64 or config["checkpoint_save_freq"] != 512))
        or spec["seed"] != 0
        or spec["scene"] != sha("upstream/Kinetix/kinetix/levels/" + spec["task"] + ".json")
    ):
        raise ValueError("Unexpected experiment")
    os.environ.update(WANDB_MODE="disabled", MPLBACKEND="Agg", SDL_VIDEODRIVER="dummy")
    with TemporaryDirectory() as tmp:
        activate(tmp, spec)
        import pydantic

        if (
            pydantic.__version__ != "2.14.4"
            or not Path(pydantic.__file__).resolve().is_relative_to(tmp)
            or not hasattr(pydantic, "ValidationInfo")
        ):
            raise RuntimeError("Expected the pinned Pydantic v2 supplement")
        print("Verified Pydantic", pydantic.__version__, flush=True)
        import jax
        import nablaengine
        from experiments import ppo

        from playgrad.native_ppo_bridge import (
            TRAINER_SHA256,
            flax_trace_api,
            native_ppo,
        )
        from reference.kinetix_family_ppo import make_config
        from reference.kinetix_family_update import run

        if (
            nablaengine.__version__ != spec["engine_version"]
            or jax.__version__ != "0.12.0.1"
            or sha(ppo.__file__) != TRAINER_SHA256
        ):
            raise RuntimeError("Incorrect training runtime")
        cfg = validate(make_config(spec["task"])[0])
        if target is None:
            if jax.default_backend() != "cpu":
                raise ValueError("Preflight is CPU-only")
            print(json.dumps(cfg, sort_keys=True), flush=True)
            return
        if (
            os.environ["PLAYGRAD_CHECK"] != spec["check"]
            or os.environ["PLAYGRAD_ENGINE"] != "control"
            or sha(Path(os.environ["DK_CACHE_DIR"]) / spec["library"]) != spec["sha256"]
            or jax.default_backend() != "gpu"
            or jax.device_count() != 1
            or jax.devices()[0].device_kind != "NVIDIA L4"
        ):
            raise ValueError(
                "Unexpected hardware, control version or precompiled library"
            )
        trainer = native_ppo(spec["task"])
        info = trainer.gym.bridge.engine.info
        if (
            info["key"] != spec["key"]
            or info["built"]
            or validate(trainer.config) != cfg
        ):
            raise ValueError("Engine mismatch, unexpected compile or settings drift")
        write(target / "effective.json", cfg)
        step, state = trainer.initialize()
        with flax_trace_api():
            result = run(step, state, trainer.config, target, source="nablaengine", stop=stop,
                         deadline=float(os.environ["PLAYGRAD_DEADLINE"])-60 if prefix else None)
        actual = result.get("completed_updates", stop)
        if (
            result["checkpoints"][-1]["optimizer_steps"] != actual * cfg["update_epochs"] * cfg["num_minibatches"]
            or result["checkpoints"][-1]["decisions"] != actual * batch
            or not result["rng_verified"]
            or result["schedule_updates"] != spec["schedule_updates"]
        ):
            raise RuntimeError("Unexpected rollout cadence")
        write(
            target / "evaluation.json",
            {
                "task": spec["task"],
                "check": spec["check"],
                "engine": nablaengine.__version__,
                "key": info["key"],
                "platform": jax.devices()[0].device_kind,
                "backend": "nabla_cuda",
                "updates": actual,
                "decisions": actual * batch,
                "optimizer_steps": result["checkpoints"][-1]["optimizer_steps"],
                "update_sha256": sha(target / "update.json"),
                "effective_sha256": sha(target / "effective.json"),
                "original_scoring": "separate postflight",
            },
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        work()
    else:
        out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
        if out.parent != Path("/outputs") or out.name in ("", ".", ".."):
            raise ValueError("Invalid run ID")
        if sys.argv[1:] == ["--child"]:
            work(out)
        elif len(sys.argv) == 1:
            left = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
            supervise([sys.executable, __file__, "--child"], out, min(600, left))
        else:
            raise ValueError("Unexpected arguments")
