"""Frozen, first-episode Kinetix evaluation of verified NablaEngine PPO checkpoints."""

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from playgrad.files import read, sha, write

CHECK = "kinetix-ppo-score"
FIRST = "kinetix-ppo-first-002"
LEVEL = "l/h4_cartpole"
LEVELS = (LEVEL, "l/mjc_hopper", "l/mjc_walker", "l/mjc_half_cheetah")
RUNTIME = (
    "task", "library", "sha256", "key", "revision", "engine_version",
    "scene", "expected_sha256", "overlay_sha256", "lock_sha256",
)
SEED = 1
ATTEMPTS = 20


def evaluation_gym(trainer):
    """Batch Kinetix's nested [attempt, level] maps for the native engine FFI."""
    import jax
    import jax.numpy as jnp
    from kinetix.environment.wrappers import LogWrapper

    from playgrad.native_ppo_bridge import NativeGym, _batch_call

    bridge = trainer.gym.bridge

    @jax.custom_batching.custom_vmap
    def levels(state, action):
        return bridge.batch_step(state, action)

    @levels.def_vmap
    def attempts(n, mapped, state, action):
        def flatten(x, batched):
            rows = x if batched else jnp.broadcast_to(x, (n, *x.shape))
            if rows.shape[:2] != (ATTEMPTS, 1):
                raise ValueError("Expected twenty attempts on one authored level")
            return rows[:, 0]

        args = jax.tree.map(flatten, (state, action), tuple(mapped))
        after = bridge.batch_step(*args)
        return jax.tree.map(lambda x: x[:, None], after), jax.tree.map(
            lambda _: True, after
        )

    class EvaluationGym(NativeGym):
        def reset(self, key, env_params=None, override_reset_state=None):
            # EvalSpec supplies the authored state, then LogWrapper passes
            # that same initial state to every auto-reset in evaluate_rnn.
            if override_reset_state is None:
                raise ValueError("Expected the canonical evaluation state")
            return self.bridge.observe(override_reset_state), override_reset_state

    env = EvaluationGym(bridge, trainer.params, trainer.static)
    env._step = _batch_call(SimpleNamespace(step=bridge.step, batch_step=levels))
    return LogWrapper(env)


def evaluate(trainer, actors):
    """Use the upstream evaluator, including its RNG splits, actor and episode masks."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import optax
    from flax.serialization import msgpack_restore
    from flax.training.train_state import TrainState
    from kinetix.models import make_network_from_config
    from kinetix.util import make_eval_fn
    from kinetix.util.eval_utils import EvalSpec

    from playgrad.native_ppo_bridge import flax_trace_api

    cfg, params = trainer.config, trainer.params
    level = trainer.gym.bridge.level.level_id
    if (
        level not in LEVELS
        or cfg["eval_levels"] != [level + ".json"]
        or cfg["train_levels_list"] != cfg["eval_levels"]
        or cfg["eval_num_attempts"] != ATTEMPTS
        or cfg["rms_norm"]
        or params.max_timesteps != 256
        or params.dense_reward_scale != 0.1
    ):
        raise ValueError("Unexpected matched evaluation configuration")
    env = evaluation_gym(trainer)
    net = make_network_from_config(env, params, cfg)
    initial = env.bridge.reset(jax.random.PRNGKey(SEED), jnp.int32(0))
    levels = jax.tree.map(lambda x: x[None], initial)
    spec = EvalSpec(levels, 1, cfg["eval_levels"], plot_videos=False)
    score = make_eval_fn(env, params, ATTEMPTS)

    @jax.jit
    def replay(state):
        return score(jax.random.PRNGKey(SEED), state, {"hand_designed": spec})[
            "hand_designed"
        ].episode_metrics

    rows = []
    state = None
    for actor, path in actors:
        if sha(path) != actor["sha256"]:
            raise ValueError("Changed frozen policy")
        model = msgpack_restore(path.read_bytes())
        if sum(x.size for x in jax.tree.leaves(model)) != 253069:
            raise ValueError("Incorrect actor-critic shape")
        if state is None:
            state = TrainState.create(
                apply_fn=net.apply, params=model, tx=optax.identity()
            )
        else:
            state = state.replace(params=model)
        started = time.monotonic()
        with flax_trace_api():
            result = jax.block_until_ready(replay(state))
        metrics = {
            k: float(np.asarray(getattr(result, k))[0])
            for k in ("episode_solve_rates", "episode_lengths", "episode_returns")
        }
        if not all(map(math.isfinite, metrics.values())):
            raise ValueError("Non-finite evaluation")
        row = dict(
            **actor,
            **metrics,
            wins=round(ATTEMPTS * metrics["episode_solve_rates"]),
            elapsed_seconds=time.monotonic() - started,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def checkpoint_grid(points, prefix, *, completed_updates=None, budget_exhausted=None):
    # Legacy complete runs predate the supervised stop fields. Require both
    # fields and a readout boundary for any shorter, successfully closed run.
    grid = [0, 1, *range(64, 762, 64), 762] if prefix else [0, 1]
    if completed_updates is not None or budget_exhausted is not None:
        if (
            not prefix
            or type(completed_updates) is not int
            or completed_updates not in grid[1:]
            or budget_exhausted is not (completed_updates < grid[-1])
        ):
            raise ValueError("Invalid supervised stop")
        grid = grid[:grid.index(completed_updates)+1]
    numbers = [p["update"] for p in points]
    if numbers != grid:
        raise ValueError("Incomplete checkpoint grid")
    actors = []
    for p in points:
        i = p["update"]
        if (
            type(i) is not int
            or p["decisions"] != i * 131072
            or p["optimizer_steps"] != i * 256
            or not re.fullmatch("[a-f0-9]{64}", p["params_sha256"])
        ):
            raise ValueError("Unexpected checkpoint metadata")
        actors.append(
            {"update": i, "decisions": p["decisions"], "sha256": p["params_sha256"]}
        )
    return actors


def source_record(name, archive=Path("reports/modal")):
    """Require completed device training and models identified by the receipt."""
    prefix = name != FIRST
    if prefix and not re.fullmatch(r"kinetix-ppo-prefix-[0-9]{3}", name):
        raise ValueError("Expected a matched Cartpole or locomotion training run")
    root = archive / name
    receipt = read(root / "receipt.json")
    plan = read(root / "reservation.json")["plan"]
    check = "kinetix-ppo-prefix" if prefix else "kinetix-ppo-first"
    level = plan["official"]["task"]
    if (
        receipt["status"] != "completed"
        or receipt["protocol_violation"]
        or receipt["returncode"] != 0
        or plan["jobs"][0]["check"] != check
        or level not in (LEVELS if prefix else (LEVEL,))
        or plan["jobs"][0]["task"] != level
        or plan["official"]["updates"] != (762 if prefix else 1)
        or plan["official"]["scene"] != sha(Path("upstream/Kinetix/kinetix/levels") / (level + ".json"))
        or plan["official"]["seed"] != 0
    ):
        raise ValueError("Expected successful seed-zero device training")

    def checked(file):
        p = root / file
        if p.is_symlink() or sha(p) != receipt["hashes"][file]:
            raise ValueError(f"Unverified training output: {file}")
        return p

    update = read(checked("update.json"))
    meta = read(checked("evaluation.json"))
    if (
        (update["level"], update["source"], update["profile"], update["platform"])
        != (level, "nablaengine", "matched", "gpu")
        or not update["rng_verified"]
        or update["schedule_updates"] != 81920
        or meta["backend"] != "nabla_cuda"
        or meta["task"] != level
        or meta["engine"] != "1.0.5"
        or meta["key"] != plan["official"]["key"]
        or meta["check"] != check
        or meta["update_sha256"] != receipt["hashes"]["update.json"]
        or meta["effective_sha256"] != sha(checked("effective.json"))
    ):
        raise ValueError("Not a verified matched PPO training run")
    actors = checkpoint_grid(
        update["checkpoints"], prefix,
        completed_updates=update.get("completed_updates"),
        budget_exhausted=update.get("budget_exhausted"),
    )
    endpoint = actors[-1]["update"]
    if (
        meta["updates"] != endpoint
        or meta["decisions"] != actors[-1]["decisions"]
        or meta["optimizer_steps"] != endpoint * 256
        or (prefix and (update["stop_update"] != 762
                       or [h["update"] for h in update["history"]] != list(range(1, endpoint+1))))
        or {f for f in receipt["hashes"] if f.endswith(".msgpack")}
        != {f"model-{row['update']}.msgpack" for row in actors}
    ):
        raise ValueError("Inconsistent PPO training endpoint")
    for row in actors:
        if sha(checked(f"model-{row['update']}.msgpack")) != row["sha256"]:
            raise ValueError("Policy does not match update")
    return {
        "source_run": name,
        "task": level,
        "actors": actors,
        "training_receipt_sha256": sha(root / "receipt.json"),
        "training_update_sha256": meta["update_sha256"],
        "training_settings_sha256": meta["effective_sha256"],
    }


def package(target, name=FIRST):
    """Publish only a fully verified score plan, never the intermediate training plan."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / "score"
        plan = _stage(pending, name)
        if plan["jobs"][0]["check"] != CHECK or plan["official"]["updates"] != 0:
            raise ValueError("Expected a frozen score-only plan")
        pending.rename(target)
    return plan


def _stage(target, name):
    """Derive an evaluation-only bundle from the same verified engine and sources."""
    from scripts import native_ppo_plan
    from scripts.modal_run import verified_inputs, verify

    source = source_record(name)
    root = Path("reports/modal") / name
    frozen = read(root / "reservation.json")["plan"]
    plan = native_ppo_plan.package(target, prefix=name != FIRST, task=source["task"])
    bundle = Path(target) / "bundle"
    spec = plan["official"]
    for k in RUNTIME:
        if spec[k] != frozen["official"][k]:
            raise ValueError(f"Training runtime drift: {k}")
    for k, digest in frozen["files"].items():
        if (
            k.startswith(
                (
                    "playgrad/",
                    "upstream/Kinetix/",
                    "reference/kinetix_family_ppo.py",
                    "scripts/kinetix_family_ppo.py",
                )
            )
            and plan["files"].get(k) != digest
        ):
            raise ValueError(f"Training source changed: {k}")
    # Preserve the dependency validator. The entry point below has no trainer loop.
    worker = bundle / "scripts/gpu_worker.py"
    shutil.copyfile(
        "scripts/native_ppo_worker.py", worker.with_name("native_ppo_worker.py")
    )
    shutil.copyfile(__file__, worker)
    for actor in source["actors"]:
        file = f"model-{actor['update']}.msgpack"
        if sha(shutil.copyfile(root / file, bundle / file)) != actor["sha256"]:
            raise ValueError("Actor changed during staging")
    spec.update(
        **source,
        check=CHECK,
        attempts=ATTEMPTS,
        evaluation_seed=SEED,
        steps=256,
        updates=0,
        decisions=0,
    )
    write(bundle / "official.json", spec)
    files = {
        str(p.relative_to(bundle)): sha(p)
        for p in bundle.rglob("*")
        if p.is_file() and p != bundle / "bundle.json"
    }
    manifest = dict(
        read(bundle / "bundle.json"),
        official=spec,
        files=files,
        source_sha256=hashlib.sha256(
            json.dumps(files, sort_keys=True).encode()
        ).hexdigest(),
    )
    write(bundle / "bundle.json", manifest)
    plan.update(**manifest, bundle_sha256=sha(bundle / "bundle.json"))
    job = plan["jobs"][0]
    job["check"] = CHECK
    verify(bundle, plan)
    verified_inputs(bundle, Path("runs/cache-transfer"), job)
    write(Path(target) / "plan.json", plan)
    return plan


def work(target=None):
    from scripts.native_ppo_worker import activate, validate

    spec = read("official.json")
    level = spec["task"]
    if level not in LEVELS or spec["scene"] != sha(Path("upstream/Kinetix/kinetix/levels") / (level + ".json")):
        raise ValueError("Unexpected evaluation scene")
    if (
        spec["check"],
        spec["attempts"],
        spec["evaluation_seed"],
        spec["steps"],
        spec["updates"],
        spec["decisions"],
    ) != (CHECK, ATTEMPTS, SEED, 256, 0, 0):
        raise ValueError("Unexpected evaluation protocol")
    os.environ.update(WANDB_MODE="disabled", MPLBACKEND="Agg", SDL_VIDEODRIVER="dummy")
    with TemporaryDirectory() as tmp:
        activate(tmp, spec)
        import jax
        import nablaengine
        import pydantic
        from experiments import ppo

        from playgrad.native_ppo_bridge import TRAINER_SHA256, native_ppo
        from reference.kinetix_family_ppo import make_config

        if (
            not Path(pydantic.__file__).resolve().is_relative_to(tmp)
            or pydantic.__version__ != "2.14.4"
            or nablaengine.__version__ != spec["engine_version"]
            or jax.__version__ != "0.12.0.1"
            or sha(ppo.__file__) != TRAINER_SHA256
        ):
            raise ValueError("Unexpected evaluation dependencies")
        actors = [(a, Path(f"model-{a['update']}.msgpack")) for a in spec["actors"]]
        settings = validate(make_config(level)[0])
        settings_sha = hashlib.sha256(
            (json.dumps(settings, sort_keys=True, indent=2) + "\n").encode()
        ).hexdigest()
        if settings_sha != spec["training_settings_sha256"] or any(
            sha(path) != item["sha256"] for item, path in actors
        ):
            raise ValueError("Mismatched actor or training settings")
        if target is None:
            if jax.default_backend() != "cpu":
                raise ValueError("CPU-only preflight")
            print(
                "Verified frozen inputs", spec["source_run"], len(actors), settings_sha
            )
            return
        if (
            os.environ["PLAYGRAD_CHECK"] != CHECK
            or os.environ["PLAYGRAD_ENGINE"] != "control"
            or sha(Path(os.environ["DK_CACHE_DIR"]) / spec["library"]) != spec["sha256"]
            or jax.default_backend() != "gpu"
            or jax.device_count() != 1
            or jax.devices()[0].device_kind != "NVIDIA L4"
        ):
            raise ValueError("Unexpected device or library")
        trainer = native_ppo(level)
        info = trainer.gym.bridge.engine.info
        if (
            info["key"] != spec["key"]
            or info["built"]
            or validate(trainer.config) != settings
        ):
            raise ValueError("Training engine or settings changed")
        rows = evaluate(trainer, actors)
        write(
            target / "evaluation.json",
            {
                "task": level,
                "check": CHECK,
                "level": level,
                "profile": "matched",
                "backend": "nabla_cuda",
                "platform": jax.devices()[0].device_kind,
                "engine": nablaengine.__version__,
                "key": info["key"],
                "jax": jax.__version__,
                "evaluation": "frozen closed loop, first episodes on the training level",
                "evaluation_seed": SEED,
                "attempts": ATTEMPTS,
                "steps": 256,
                "dense_reward_scale": 0.1,
                "source_run": spec["source_run"],
                "training_receipt_sha256": spec["training_receipt_sha256"],
                "update_sha256": spec["training_update_sha256"],
                "effective_sha256": settings_sha,
                "checkpoints": rows,
            },
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--preflight"]:
        work()
    elif sys.argv[1:] in ([], ["--child"]) and "PLAYGRAD_RUN_ID" in os.environ:
        from playgrad.supervisor import run

        out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
        if out.parent != Path("/outputs") or out.name in ("", ".", ".."):
            raise ValueError("Invalid run ID")
        if sys.argv[1:] == ["--child"]:
            work(out)
        else:
            left = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
            run([sys.executable, __file__, "--child"], out, min(600, left))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--out", type=Path, required=True)
        parser.add_argument("--source", default=FIRST)
        args = parser.parse_args()
        print(package(args.out, args.source)["jobs"])
