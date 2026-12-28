"""Pinned single-level PPO recipes. The CLI only runs offline CPU preflight checks."""

import argparse
import json
import subprocess
from pathlib import Path

from playgrad.files import read, sha, write

LEVELS = (
    "l/h4_cartpole",
    "l/hard_cartpole_thrust",
    "l/hard_cartpole_wheels",
    "l/mjc_hopper",
    "l/mjc_hopper_easy",
    "l/mjc_walker",
    "l/mjc_walker_easy",
    "l/mjc_half_cheetah",
    "l/mjc_half_cheetah_easy",
)
PROFILES = ("upstream", "matched")
SOURCE = Path(__file__).resolve().parents[1] / "upstream/Kinetix"


def overrides(level, profile="matched"):
    """The README single-list command with L capacity and automatic evaluation."""
    if level not in LEVELS or profile not in PROFILES:
        raise ValueError((level, profile))
    result = [
        "train_levels=l",
        "env_size=l",
        "eval=eval_auto",
        "train_levels.train_levels_list=" + json.dumps([level + ".json"]),
    ]
    if profile == "matched":
        scene = read(SOURCE / "kinetix/levels" / (level + ".json"))
        result.extend([
            "env=symbolic",
            "env.action_type=continuous",
            "env.dense_reward_scale=" + str(scene["env_params"]["dense_reward_scale"]),
        ])
    return result


def resolve(level, profile="matched"):
    """JSON-safe audit. Use reference.kinetix_family_ppo.make_config for runtime enums."""
    import contextlib
    from scripts.official_kinetix import PINS, compose_recipe, effective, normalized

    argv = overrides(level, profile)
    with contextlib.chdir(SOURCE.parents[1]):
        raw, order, origins = compose_recipe(SOURCE, "ppo", argv)
        config = normalized("release", "ppo", raw)
        level_hash = sha(SOURCE / "kinetix/levels" / (level + ".json"))
        if level_hash != read("locks/inventory.json")["level_files"][level + ".json"]:
            raise ValueError("Unrecognized authored scene")
    return {
        "level": level,
        "level_sha256": level_hash,
        "revision": PINS["release"],
        "profile": profile,
        "experiment": "ppo",
        "argv": argv,
        "hydra_merge_order": order,
        "origins": origins,
        "normalized": config,
        "effective": effective("release", "ppo", config),
    }


def settings():
    recipes = {profile: {level: resolve(level, profile) for level in LEVELS} for profile in PROFILES}
    pinned = read("reports/official/kinetix/release/ppo-list-l.json")
    profiles = {}
    for profile, rows in recipes.items():
        template = rows[LEVELS[0]]
        changed = {}
        for level, recipe in rows.items():
            cfg = recipe["normalized"]
            scene = read(SOURCE / "kinetix/levels" / (level + ".json"))
            if profile == "matched" and any(
                cfg[k] != scene[k] for k in ("env_params", "static_env_params")
            ):
                raise ValueError("Authored physics, reward or static capacity changed")
            if cfg["eval_levels"] != cfg["train_levels_list"] or cfg["eval_levels"] != [level + ".json"]:
                raise ValueError("Expected one train/eval scene")
            if recipe["effective"]["training_decisions"] != cfg["total_timesteps"]:
                raise ValueError("Incomplete checkpoint block")
            if any(v != pinned["normalized"][k] for k, v in cfg.items() if k in {
                "total_timesteps", "num_train_envs", "num_steps", "lr", "gamma",
                "gae_lambda", "clip_eps", "update_epochs", "num_minibatches", "seed",
            }):
                raise ValueError("PPO budget or optimizer changed")
            changed[level] = {
                "sha256": recipe["level_sha256"],
                "argv": recipe["argv"],
                "normalized_delta": {k: v for k, v in cfg.items() if v != template["normalized"][k]},
            }
        profiles[profile] = {"example": template, "scenes": changed}
    cfg = profiles["upstream"]["example"]["normalized"]
    batch = cfg["num_train_envs"] * cfg["num_steps"]
    total = cfg["total_timesteps"]
    updates, remainder = divmod(total, batch)
    if remainder or updates != cfg["num_updates"]:
        raise ValueError("Non-integral rollout count")
    sources = {
        file for profile in profiles.values()
        for file in profile["example"]["hydra_merge_order"]
    } | {
        "README.md", "experiments/ppo.py", "kinetix/models/actor_critic.py",
        "kinetix/util/config.py", "kinetix/environment/env.py",
        "kinetix/environment/ued/ued.py", "kinetix/environment/spaces.py",
    }
    return {
        "profiles": profiles,
        "source_sha256": {k: sha(SOURCE / k) for k in sorted(sources)},
        "kinetix_lock_sha256": sha("locks/kinetix-linux-aarch64.txt"),
        "training_only": {
            "actions_per_rollout": batch,
            "actions_per_level": total,
            "actions_per_profile": total * len(LEVELS),
            "updates_per_level": updates,
            "adam_steps_per_level": updates * cfg["num_minibatches"] * cfg["update_epochs"],
            "checkpoint_blocks_per_level": updates // cfg["checkpoint_save_freq"],
            "evaluations_per_level": updates // cfg["eval_freq"],
            "extrapolated_generalist_l40s_hours_per_level": 14 * total / 1e9,
        },
    }


def worker(check, profile):
    import resource
    import time
    from importlib.metadata import version
    from reference.kinetix_family_ppo import first_decisions, trace

    start = time.monotonic()
    if check == "settings":
        return settings()
    if check == "shape":
        result = trace(LEVELS[0], profile)
    else:
        result = first_decisions(LEVELS, profile)
    result.update(
        profile=profile,
        versions={k: version(k) for k in ("jax", "jax2d", "distrax", "flax", "optax")},
        elapsed_seconds=time.monotonic() - start,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return result


def main():
    from scripts.official_kinetix import launch_environment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--check", choices=("settings", "shape", "forward"), required=True)
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.check == "settings") != (args.profile is None):
        parser.error("Specify --profile for shape and forward only")
    if args.worker:
        result = worker(args.check, args.profile)
        write(args.out, result)
        return
    python, env = launch_environment("release")
    cmd = [python, "-m", "scripts.kinetix_family_ppo", "--worker", "--out", str(args.out),
           "--check", args.check]
    if args.profile:
        cmd.extend(["--profile", args.profile])
    subprocess.run(cmd, env=env, check=True, timeout=150)


if __name__ == "__main__":
    main()
