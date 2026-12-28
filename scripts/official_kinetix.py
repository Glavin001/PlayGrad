"""Inspect pinned Hydra training recipes without invoking a training loop.

Each revision uses a separate subprocess, source root and Python environment.
"""

import argparse
import ast
import contextlib
import copy
import io
import json
import math
import os
import shlex
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

from playgrad.files import read, sha, write

BASE = Path("reports/official/kinetix")
ROOTS = {"tag": Path("upstream/Kinetix-paper"), "release": Path("upstream/Kinetix")}
PINS = {
    "tag": "eed109cb40d777f5ca62eddda134d74d92543870",
    "release": "80ee9c292837c825cafaf9889323fdcc212efd1b",
}
WRAPPER = Path("reference/kinetix_ppo.py")
H4 = ["train_levels=s", 'train_levels.train_levels_list=["s/h4_thrust_aim.json"]']
SFL_REPORT = Path("reports/kinetix_sfl_original.json")
PPO_REPORT = Path("reports/original-ppo-dense")
IGNORED = {"log_save_path", "random_hash"}


def wrapper_overrides():
    program = ast.parse(WRAPPER.read_text())
    calls = [
        node
        for node in ast.walk(program)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "compose"
    ]
    if len(calls) != 1:
        raise ValueError("Expected one H4 training configuration")
    args = {kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords}
    if args["config_name"] != "ppo":
        raise ValueError("Unexpected H4 entrypoint")
    return args["overrides"]


def recipes(revision):
    old = revision == "tag"
    selected = {
        "ppo": ("ppo", []),
        "sfl": ("sfl", []),
        "plr": ("plr", []),
        "dr": ("plr", ["ued.replay_prob=0"]),
        "accel": ("plr", ["ued=accel"]),
        "ppo-h4": ("ppo", H4),
        "ppo-random": ("ppo", ["train_levels=random"]),
        "sfl-depth": ("sfl", ["model.transformer_depth=8"]),
        "ppo-mixed": (
            "ppo",
            [
                "train_levels=l",
                "env_size=l",
                "eval_env_size=l" if old else "eval=eval_auto",
                'train_levels.train_levels_list=["s/h2_one_wheel_car","l/h11_obstacle_avoidance"]',
            ],
        ),
    }
    for size in "sml":
        selected["ppo-list-" + size] = (
            "ppo",
            [
                "train_levels=" + size,
                "env_size=" + size,
                "eval_env_size=" + size if old else "eval=eval_auto",
            ],
        )
        selected["sfl-" + size] = (
            "sfl",
            ["env_size=" + size, "eval=" + size] + (["eval_env_size=" + size] if old else []),
        )
    if not old:
        selected.update(
            {
                "h4-local": ("ppo", wrapper_overrides()),
                "ppo-pixels": ("ppo", ["env=pixels"]),
                "offline-bc": ("offline_bc", []),
                "sfl-dr": ("sfl", ["ued.sampled_envs_ratio=0"]),
            }
        )
    return selected


def source_hashes():
    result = {}
    for path in Path("upstream/jaxued-paper/src").rglob("*.py"):
        result[str(path)] = sha(path)
    for name, root in ROOTS.items():
        head = (root / ".git/HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            head = (
                (root / ".git" / ref).read_text().strip()
                if (root / ".git" / ref).exists()
                else {
                    r: h
                    for h, r in (
                        line.split()
                        for line in (root / ".git/packed-refs").read_text().splitlines()
                        if line and line[0] not in "#^"
                    )
                }[ref]
            )
        if head != PINS[name]:
            raise ValueError(f"unexpected {name} revision {head}")
        for glob in [
            "configs/**/*.yaml",
            "experiments/*.py",
            "kinetix/**/*.py",
            "README.md",
            "pyproject.toml",
            "examples/example_pretrained.py",
        ]:
            for p in sorted(root.glob(glob)):
                result[str(p)] = sha(p)
    for p in [
        WRAPPER,
        "reference/kinetix_ppo_eval.py",
        "reference/kinetix_ppo_state.py",
        "scripts/kinetix-ppo.sh",
        "scripts/kinetix-ppo-dense.sh",
        "scripts/kinetix-ppo-eval.sh",
        "scripts/kinetix_sfl_run.sh",
        "scripts/kinetix_sfl_fetch.py",
        "scripts/kinetix_sfl_report.py",
        "locks/kinetix-linux-aarch64.txt",
    ]:
        result[str(p)] = sha(p)
    return result


def compose_recipe(root, experiment, overrides):
    """Follow Hydra's actual ordered defaults. Include overwritten scalar values and source lines."""
    import yaml
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.types import RunMode
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str((root / "configs").resolve()), version_base=None):
        cfg = compose(config_name=experiment, overrides=overrides)
        loader = GlobalHydra.instance().hydra.config_loader
        order = loader.compute_defaults_list(
            config_name=experiment, overrides=overrides, run_mode=RunMode.RUN
        ).defaults
    files = []
    provenance = {}

    def walk(mapping, tree, prefix):
        for k, node in tree.value:
            name = k.value
            if name == "defaults":
                continue
            full = prefix + name
            if isinstance(node, yaml.MappingNode):
                walk(mapping[name], node, full + ".")
            else:
                provenance.setdefault(full, []).append([f"{path}:{k.start_mark.line + 1}", mapping[name]])

    for row in order:
        if row.config_path.startswith("hydra/"):
            continue
        path = Path("configs") / (row.config_path + ".yaml")
        files.append(str(path))
        raw = (root / path).read_text()
        walk(
            OmegaConf.to_container(OmegaConf.create(raw)),
            yaml.compose(raw),
            row.package + "." if row.package else "",
        )
    for i, override in enumerate(overrides):
        field = override.partition("=")[0]
        if field in provenance:
            value = OmegaConf.select(cfg, field)
            if OmegaConf.is_config(value):
                value = OmegaConf.to_container(value)
            provenance[field].append([f"argv[{i}]", value])
    raw = OmegaConf.to_container(cfg, resolve=True)

    def check(obj, prefix=""):
        for k, v in obj.items():
            p = prefix + k
            if isinstance(v, dict):
                check(v, p + ".")
            elif v != provenance[p][-1][1]:
                raise ValueError(f"Missing source for {p}")

    check(raw)
    return raw, files, provenance


def normalized(revision, experiment, raw):
    name = {"ppo": "PPO", "offline_bc": "SFL-BC-OFFLINE", "plr": "PLR", "sfl": "SFL"}[experiment]
    ued = raw.get("ued", {})
    if ued.get("use_accel"):
        name = "ACCEL"
    if ued.get("replay_prob") == 0:
        name = "DR"
    if ued.get("sampled_envs_ratio") == 0:
        name = "SFL-DR"
    import kinetix.util.config as cfg
    from flax.serialization import to_state_dict

    if Path(cfg.__file__).resolve() != (ROOTS[revision] / "kinetix/util/config.py").resolve():
        raise ValueError("Wrong Kinetix import path")
    with (
        tempfile.TemporaryDirectory() as td,
        contextlib.chdir(td),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        config = cfg.normalise_config(copy.deepcopy(raw), name)
        params, static = cfg.generate_params_from_config(config)
    config.update(env_params=to_state_dict(params), static_env_params=to_state_dict(static))
    return json.loads(json.dumps({k: v for k, v in config.items() if k not in IGNORED}, default=str))


def effective(revision, experiment, c):
    """Single process and device. Counts are training actions, excluding evaluation and curriculum selection."""
    old = revision == "tag"
    n, h, outer = c["num_train_envs"], c["num_steps"], c.get("outer_rollout_steps", 1)
    updates, ev, cp = c["num_updates"], c["eval_freq"], c["checkpoint_save_freq"]
    if experiment == "offline_bc":
        return {
            "optimizer_steps": c["total_timesteps"] // c["minibatch_size"],
            "dataset_required": True,
            "algorithm": "offline imitation",
            "env_decisions": 0,
        }
    rounds = updates
    if experiment == "plr":
        rounds = updates // cp * (cp // ev) * ev
    if experiment == "ppo" and not old:
        rounds = math.ceil(updates / cp) * cp
    result = {
        "nominal_updates": updates,
        "loop_iterations": rounds,
        "training_decisions": rounds * n * h * outer,
        "minibatch_transitions": n * h // c["num_minibatches"],
        "adam_steps_per_ppo_update": c["num_minibatches"] * c["update_epochs"],
        "dense_progress_coefficient": c["env_params"]["dense_reward_scale"]
        * (c["dense_reward_scale"] if old and experiment != "ppo" else 1.0),
        "evaluation_enabled": experiment != "ppo" or c["use_wandb"],
        "max_episode_decisions": c["env_params"]["max_timesteps"],
    }
    if experiment == "sfl":
        if updates % ev:
            raise ValueError("SFL requires whole evaluation blocks")
        frequency = c.get("buffer_update_frequency", ev)
        active = c["sampled_envs_ratio"] > 0
        epochs = updates // ev
        pool = c["batch_size"] * c["num_batches"]
        interval = math.lcm(ev, frequency)
        result.update(
            rollout_episodes=1 if c.get("learnability_mode") == "timesteps" else None,
            selection_pool=pool if active else 0,
            sampled_envs=int(n * c["sampled_envs_ratio"]),
            new_envs=int(n * (1 - c["sampled_envs_ratio"])),
            buffer_interval=interval if active else None,
            buffer_replacements=len(range(0, updates, interval)) if active else 0,
            selection_calls=epochs if active else 0,
            candidate_rollout_steps_per_call=pool * c["rollout_steps"] if active else 0,
        )
    return result


def resolve(revision, key):
    experiment, overrides = recipes(revision)[key]
    raw, files, origins = compose_recipe(ROOTS[revision], experiment, overrides)
    config = normalized(revision, experiment, raw)
    return {
        "revision": PINS[revision],
        "experiment": experiment,
        "argv": overrides,
        "hydra_merge_order": files,
        "origins": origins,
        "normalized": config,
        "effective": effective(revision, experiment, config),
    }


def launch_environment(revision):
    source = ROOTS[revision].resolve()
    interpreter = Path(
        "/paper/venv/bin/python" if revision == "tag" else ".venv-kinetix/bin/python"
    ).absolute()
    paths = [str(source), str(Path.cwd())]
    if revision == "tag":
        paths.insert(1, str(Path("upstream/jaxued-paper/src").resolve()))
    return str(interpreter), dict(
        os.environ, PYTHONPATH=os.pathsep.join(paths), WANDB_MODE="disabled", JAX_PLATFORMS="cpu"
    )


def execute_config(revision, key, out, *, with_jaxued=False):
    """Run Hydra's print-only command. Compare stdout back to the in-process composition."""
    from omegaconf import OmegaConf

    experiment, overrides = recipes(revision)[key]
    interpreter, env = launch_environment(revision)
    if with_jaxued:
        env["PYTHONPATH"] += os.pathsep + str(Path("upstream/jaxued-paper/src").resolve())
    command = [interpreter, "experiments/" + experiment + ".py", *overrides, "--cfg", "job"]
    proc = subprocess.run(
        command, check=False, cwd=ROOTS[revision], env=env, timeout=150, capture_output=True, text=True
    )
    result = {"command": shlex.join(command), "exit": proc.returncode}
    if with_jaxued:
        result["additional_import_path"] = "upstream/jaxued-paper/src"
    if proc.returncode:
        result["failure"] = proc.stderr.strip().splitlines()[-1]
        if not (
            revision == "release"
            and key == "plr"
            and not with_jaxued
            and "No module named 'jaxued'" in result["failure"]
        ):
            raise RuntimeError(proc.stderr)
        return result
    raw, _, _ = compose_recipe(ROOTS[revision], experiment, overrides)
    stdout = proc.stdout[proc.stdout.index("env:\n") :]
    if OmegaConf.to_container(OmegaConf.create(stdout)) != raw:
        raise ValueError("Hydra entrypoint differs from composed settings")
    path = out / "jobs" / (key + ("-jaxued" if with_jaxued else "") + ".yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(stdout)
    result["job_sha256"] = sha(path)
    return result


def collect(revision, destination, probe=True):
    folder = destination / revision
    manifest = {}
    for key in recipes(revision):
        detail = resolve(revision, key)
        path = folder / (key + ".json")
        write(path, detail)
        manifest[key] = sha(path)
        if key == "h4-local":
            verify_wrapper(detail["normalized"])
    jobs = {}
    if probe:
        for key in ["ppo", "sfl", "plr", "ppo-h4"] + (["offline-bc"] if revision == "release" else []):
            jobs[key] = execute_config(revision, key, folder)
            print(revision, key, jobs[key]["exit"], flush=True)
        if revision == "release":
            jobs["plr-jaxued"] = execute_config(revision, "plr", folder, with_jaxued=True)
    write(
        folder / "index.json",
        {
            "revision": PINS[revision],
            "profiles": manifest,
            "jobs": jobs,
            "versions": {
                p: version(p)
                for p in ["jax", "jaxlib", "jax2d", "numpy", "optax", "flax", "hydra-core", "omegaconf"]
            },
        },
    )


def verify_wrapper(cfg):
    archive = read(PPO_REPORT / "config.json")
    for k in IGNORED:
        archive.pop(k)
    if cfg != archive:
        diff = [k for k in set(archive) | set(cfg) if archive.get(k) != cfg.get(k)]
        raise ValueError(f"H4 resolved settings differ from the archived run: {diff}")
    init = read(PPO_REPORT / "initial.json")
    if (init["seed"], init["envs"], init["steps"]) != (
        cfg["seed"],
        cfg["num_train_envs"],
        cfg["num_steps"],
    ):
        raise ValueError("H4 hardcoded reported dimensions disagree with configuration")
    decisions = cfg["num_train_envs"] * cfg["num_steps"]
    adam = cfg["num_minibatches"] * cfg["update_epochs"]
    for path in ["metrics.jsonl", "states.jsonl"]:
        first = int(path == "metrics.jsonl")
        rows = [json.loads(r) for r in (PPO_REPORT / path).read_text().splitlines()]
        if len(rows) != cfg["num_updates"] + 1 - first:
            raise ValueError("Wrong update count")
        for i, r in enumerate(rows, first):
            if (
                r["update"] != i
                or r["decisions"] != i * decisions
                or (not first and r["optimizer_steps"] != i * adam)
            ):
                raise ValueError("Wrong update or optimizer cadence")
    return {
        "training_decisions": cfg["num_updates"] * decisions,
        "decisions_per_update": decisions,
        "optimizer_steps": cfg["num_updates"] * adam,
        "steps_per_update": adam,
    }


def compare(label, a, b):
    if a != b:
        keys = set(a) | set(b) if isinstance(a, dict) and isinstance(b, dict) else set()
        detail = [k for k in sorted(keys) if a.get(k) != b.get(k) or (k in a) != (k in b)]
        raise ValueError(f"Changed {label}: {detail[:10]}")


def check(folder):
    compare("sources or launchers", source_hashes(), read(folder / "sources.json"))
    for revision in ROOTS:
        index = read(folder / revision / "index.json")
        compare("pin", index["revision"], PINS[revision])
        compare("recipe set", sorted(recipes(revision)), sorted(index["profiles"]))
        for name, (experiment, args) in recipes(revision).items():
            path = folder / revision / (name + ".json")
            x = read(path)
            compare("resolved profile " + name, sha(path), index["profiles"][name])
            compare("overrides " + name, args, x["argv"])
            compare(
                "loop settings " + name, effective(revision, experiment, x["normalized"]), x["effective"]
            )
            if name == "h4-local":
                verify_wrapper(x["normalized"])
        for name, d in index["jobs"].items():
            if d["exit"] == 0:
                compare(
                    "entrypoint " + name,
                    sha(folder / revision / "jobs" / (name + ".yaml")),
                    d["job_sha256"],
                )
    for file, digest in read(folder / "evidence.json")["sha256"].items():
        compare("measured evidence " + file, sha(file), digest)
    print("Source files, resolved settings and recorded counters verified.")


def replay(agent, size, target):
    """Run exactly one fresh release evaluation, checking all rates and retaining differences."""
    from scripts.kinetix_sfl_fetch import checkpoint
    from scripts.kinetix_sfl_report import original_rows

    check(BASE)
    if target.exists():
        raise FileExistsError(target)
    directory = checkpoint(agent)
    python, env = launch_environment("release")
    cmd = [
        python,
        "-u",
        "upstream/Kinetix/examples/example_pretrained.py",
        "--checkpoint_dir",
        str(directory),
        "--size",
        size,
        "--num_attempts",
        "20",
    ]
    p = subprocess.run(cmd, check=True, env=env, text=True, stdout=subprocess.PIPE, timeout=540)
    names = [n for n in read("locks/inventory.json")["kinetix"] if n.startswith(size + "/")]
    wins = original_rows(p.stdout, names)
    reference = read(SFL_REPORT)["agents"][agent]["wins_by_id"]
    different = {
        n: [reference[n]["original"], wins[n]] for n in names if reference[n]["original"] != wins[n]
    }
    write(target, {"command": cmd, "wins": wins, "changed": different, "stdout": p.stdout})
    if different:
        raise ValueError("Some replay outcomes differ. See " + str(target))


def evidence():
    from scripts.kinetix_sfl_fetch import HASHES, checkpoint
    from scripts.kinetix_sfl_report import original_rows

    release = read(SFL_REPORT)
    paired = read("reports/kinetix_sfl.json")
    inventory = read("locks/inventory.json")["kinetix"]
    agents = {}
    for agent in HASHES:
        folder = checkpoint(agent)
        config = read(folder / "config.json")
        rows = {}
        for size in "sml":
            names = [n for n in inventory if n.startswith(size + "/")]
            rows.update(original_rows((folder / (size + ".txt")).read_text(), names))
        archived = release["agents"][agent]
        compare("checkpoint digest", HASHES[agent], archived["sha256"])
        compare("raw rates", rows, {n: row["original"] for n, row in archived["wins_by_id"].items()})
        scores = paired["agents"][agent]["scores"]
        for group, s in scores.items():
            total = sum(v for n, v in rows.items() if group == "all" or n.startswith(group + "/"))
            compare("pooled wins", total, s["original_wins"])
            compare(
                "checkpoint target", config["evaluation"]["hand_designed"][group], s["checkpoint_card"]
            )
        agents[agent] = {
            "scores": scores,
            "training": config["training"],
            "model": config["model"],
            "env": config["env"],
            "checkpoint_hashes": HASHES[agent],
            "targets": config["evaluation"],
            "raw_sha256": {k: sha(folder / (k + ".txt")) for k in "sml"},
        }
    h4 = verify_wrapper(read(BASE / "release/h4-local.json")["normalized"])
    e = read(PPO_REPORT / "evaluation.json")
    wins = [round(r["episode_solve_rates"] * e["attempts"]) for r in e["checkpoints"]]
    h4.update(
        wins=wins,
        first_peak=wins.index(max(wins)),
        attempts=e["attempts"],
        evaluation_seed=e["evaluation_seed"],
    )
    files = [
        SFL_REPORT,
        "reports/kinetix_sfl.json",
        "reports/kinetix_sfl_prefix.json",
        "locks/inventory.json",
        *[
            PPO_REPORT / p
            for p in (
                "config.json",
                "initial.json",
                "metrics.jsonl",
                "states.jsonl",
                "evaluation.json",
                "audit.json",
            )
        ],
    ]
    return {"agents": agents, "h4": h4, "sha256": {str(p): sha(p) for p in files}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    args = cli.add_subparsers(dest="cmd", required=True)
    args.add_parser("check")
    args.add_parser("verify")
    args.add_parser("capture")
    for cmd in ["_collect", "_verify", "show"]:
        sub = args.add_parser(cmd)
        sub.add_argument("revision", choices=ROOTS)
        if cmd == "show":
            sub.add_argument("profile")
    p = args.add_parser("replay")
    p.add_argument("agent", choices=["sfl-paper", "sfl-1m-envs"])
    p.add_argument("size", choices=list("sml"))
    p.add_argument("output", type=Path)
    ns = cli.parse_args()
    if ns.cmd == "replay":
        return replay(ns.agent, ns.size, ns.output)
    if ns.cmd == "check":
        return check(BASE)
    if ns.cmd == "show":
        check(BASE)
        if ns.profile not in recipes(ns.revision):
            cli.error("Unknown recipe")
        print((BASE / ns.revision / (ns.profile + ".json")).read_text())
        return
    if ns.cmd == "_collect":
        return collect(ns.revision, BASE)
    if ns.cmd == "_verify":
        for key in recipes(ns.revision):
            compare("live " + key, resolve(ns.revision, key), read(BASE / ns.revision / (key + ".json")))
        print(ns.revision, "Hydra and normalisation verified.")
        return
    capture = ns.cmd == "capture"
    if not capture:
        check(BASE)
    for revision in ROOTS:
        exe, env = launch_environment(revision)
        subprocess.run(
            [exe, __file__, "_collect" if capture else "_verify", revision], env=env, check=True
        )
    if capture:
        write(BASE / "sources.json", source_hashes())
        write(BASE / "evidence.json", evidence())
        check(BASE)


if __name__ == "__main__":
    main()
