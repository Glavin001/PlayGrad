"""Offline catalog of PlayGrad CPU fits. No SDK, network or credentials.

A record is a training output directory, which may contain several matched fits.
Keep the original step coordinates, sparse curves and baselines. Only explicitly
listed files are eligible. Never include supervisor commands, trial inputs, Python
sources, model bundles containing code, preflights or downloaded checkpoints.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import tomllib
import zipfile
from pathlib import Path

PILOTS = ("pilot/aim", "pilot/aim2d", "pilot/thrust", "pilot/craft")
EPOCHS = (
    "level-epoch-example",
    "player-epoch",
    "mixed-epoch",
    "entity-epoch",
    "edge-extension",
)
BRIDGE = "official/bridge/learner/"
FIRST_PPO = "kinetix-ppo-first"
CPU_PPO_FAMILIES = {
    "hopper": "l/mjc_hopper",
    "walker": "l/mjc_walker",
    "halfcheetah": "l/mjc_half_cheetah",
}
PPO_SETTINGS = [
    "activation",
    "action_type_str",
    "observation_type_str",
    "actor_depth",
    "actor_width",
    "critic_depth",
    "critic_width",
    "recurrent_model",
    "anneal_lr",
    "warmup_lr",
    "rms_norm",
    "lr",
    "clip_eps",
    "ent_coef",
    "gae_lambda",
    "gamma",
    "max_grad_norm",
    "vf_coef",
    "num_minibatches",
    "num_steps",
    "num_train_envs",
    "num_updates",
    "update_epochs",
    "seed",
    "total_timesteps",
    "dense_reward_scale",
    "frame_skip",
]
ROOTS = (
    *PILOTS,
    *EPOCHS,
    "level-epochs",
    "edge-fork",
    "visual",
    "visual-native",
    "mistline-adaptation",
    "original-ppo",
    "original-ppo-dense",
    "critic-free/run",
    "critic-free/dense",
    BRIDGE + "cli",
    BRIDGE + "release",
)
PRIVATE = re.compile(
    r"api[_-]?key|password|private[_-]?key|secret|credential|token|authorization|(?:^|[_.-])auth(?:$|[_.-])|bearer\s|wandb_v1_",
    re.IGNORECASE,
)
LOCAL = re.compile(
    r"(?:^|[\s=\"'])(?:/[^/\s]|~/|[A-Za-z]:[\\/])|(?:/Users/|/work/|/home/|/root/|/tmp/|/private/|/cache/)|://"
)
SAFE_KEY = re.compile(r"[a-zA-Z0-9_. /-]{1,100}")


def _relative(path):
    path = Path(path)
    if path.is_absolute():
        path = path.relative_to(Path.cwd())
    if (
        not path.parts
        or ".." in path.parts
        or any(p in ("modal", "modal-ledger") for p in path.parts)
        or any(p.is_symlink() for p in (path, *path.parents))
    ):
        raise ValueError("Expected a workspace-local CPU run without symbolic links")
    return path


def _check(value):
    if isinstance(value, dict):
        for key, v in value.items():
            _check(key)
            _check(v)
    elif isinstance(value, list):
        for v in value:
            _check(v)
    elif isinstance(value, str) and (PRIVATE.search(value) or LOCAL.search(value)):
        raise ValueError("Local path or private field in public training metadata")


def _numbers(obj, prefix=""):
    """Preserve dictionary metrics, omitting per-trial arrays and free text."""
    values = {}
    for key, value in obj.items():
        if not SAFE_KEY.fullmatch(key):
            continue
        if type(value) in (int, float, bool) and math.isfinite(value):
            values[prefix + key] = int(value) if type(value) == bool else value
        elif isinstance(value, dict):
            values.update(_numbers(value, prefix + key + "/"))
    return values


def _check_arrays(path):
    # NPZ metadata is compressed. Inspect its NPY envelope and text before
    # handing off the original bytes. Never allow pickle/object arrays.
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            name = member.filename
            if not name.endswith(".npy") or ".." in Path(name).parts:
                raise ValueError("Expected an array-only checkpoint")
            _check(name)
            with archive.open(member) as f:
                if f.read(8) != b"\x93NUMPY\x01\x00":
                    raise ValueError("Unexpected array format")
                header = ast.literal_eval(
                    f.read(int.from_bytes(f.read(2), "little")).decode("latin1")
                )
                dtype = header["descr"]
                if name == "__meta__.npy" and dtype == "|u1":
                    _check(json.loads(f.read(1 << 20)))
                elif name in ("buttons.npy", "requests.npy") and dtype.startswith("<U"):
                    _check(f.read(1 << 20).decode("utf-32-le").split("\x00"))
                elif not re.fullmatch(r"[<|>]([if][1248]|u[248]|b1)", dtype):
                    raise ValueError("Unexpected checkpoint dtype")


class _Run:
    def __init__(self, folder, slug):
        self.folder = _relative(folder)
        self.files = []
        self.config = {"runtime": "cpu"}
        self.summary = {}
        self.history = {}
        self.slug = slug

    def add(self, name, digest=None):
        path = _relative(self.folder / name)
        if not path.is_file():
            raise ValueError(f"Missing expected training file {name}")
        if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Training file checksum mismatch for {name}")
        if path.suffix == ".npz":
            _check_arrays(path)
        elif path.suffix != ".msgpack":
            raw = path.read_text()
            if path.suffix == ".toml":
                _check(raw)
                value = tomllib.loads(raw)
            elif path.suffix == ".jsonl":
                value = [json.loads(line) for line in raw.splitlines() if line.strip()]
            else:
                value = json.loads(raw)
            _check(value)
            self.files.append(path)
            return value
        self.files.append(path)

    def save_config(self, data, fields):
        self.config.update(
            {
                k: data[k]
                for k in fields.split()
                if k in data and type(data[k]) in (float, int, bool, str)
            }
        )

    def log(self, update, values, prefix=""):
        if type(update) != int or update < 0:
            raise ValueError("Expected a nonnegative integer training index")
        row = self.history.setdefault(update, {"update": update})
        for k, v in _numbers(values, prefix).items():
            if k in row and row[k] != v:
                raise ValueError("Conflicting metrics at one update")
            row[k] = v

    def ckpts(self, updates, full=()):
        for prefix, indices in (("actor", updates), ("full", full)):
            for i in indices:
                self.add(f"ckpt/{prefix}_{i:06d}.npz")

    def result(self, job_type, group="exploratory", axis="optimizer_step"):
        _check(self.config)
        self.config["history_axis"] = axis
        history = [self.history[i] for i in sorted(self.history)]
        files = sorted(self.files)
        if not history or len(set(files)) != len(files):
            raise ValueError("Expected logged training and distinct files")
        self.summary.update(
            history_rows=len(history),
            last_index=history[-1]["update"],
            checkpoint_files=sum(p.suffix in (".npz", ".msgpack") for p in files),
        )
        return {
            "id": "cpu-" + self.slug,
            "group": group,
            "job_type": job_type,
            "config": self.config,
            "summary": self.summary,
            "history": history,
            "files": files,
        }


def ppo_history(data, settings, hashes, score=None):
    """Validate CPU and GPU rollout snapshots without loading model contents."""
    cfg = {key: settings[key] for key in PPO_SETTINGS if key in settings}
    if not all(type(v) in (int, float, bool, str) for v in cfg.values()):
        raise ValueError("Expected scalar PPO settings")
    for k in ("num_train_envs", "num_steps"):
        if k in cfg and cfg[k] != data[k]:
            raise ValueError("PPO batch mismatch")
    cfg.update(
        {
            k: data[k]
            for k in (
                "level",
                "profile",
                "source",
                "platform",
                "jax",
                "schedule_updates",
                "num_train_envs",
                "num_steps",
            )
        }
    )
    cfg["history_axis"] = "rollout_update"
    _check(cfg)
    if hashes["state_schema.json"] != data["schema_sha256"]:
        raise ValueError("PPO state schema mismatch")
    complete = "update.json" in hashes
    points = data["checkpoints"]
    grid = [0, 1] if complete else [0]
    prefix = "stop_update" in data
    if prefix:
        if (data["stop_update"], data["readout_interval"], data["checkpoint_interval"],
                data["schedule_updates"]) != (762, 64, 512, 81920):
            raise ValueError("Unexpected PPO prefix schedule")
        end = len(data["history"])
        grid = [0, 1, *range(64, 762, 64), 762]
        timed = (data["source"] == "original" or
                 data["source"] == "nablaengine" and data["level"] in
                 ("l/mjc_hopper","l/mjc_walker","l/mjc_half_cheetah"))
        early = (timed and data.get("budget_exhausted") is True
                 and 0 < end < data["stop_update"] and data.get("completed_updates") == end)
        if end not in grid or complete and end != data["stop_update"] and not early:
            raise ValueError("Incomplete PPO readout")
        if complete and timed:
            if data.get("completed_updates") != end or data.get("budget_exhausted") is not early:
                raise ValueError("Inconsistent PPO completion")
            cfg.update(completed_updates=end, budget_exhausted=early)
        grid = grid[:grid.index(end) + 1]
        cfg.update(stop_update=data["stop_update"], readout_interval=data["readout_interval"])
    if [p["update"] for p in points] != grid:
        raise ValueError("Unexpected PPO rollout cadence")
    if complete and data["rng_verified"] is not True:
        raise ValueError("Unverified PPO RNG")
    rows = []
    for i, point in zip(grid, points, strict=True):
        if (
            point["params_sha256"] != hashes[f"model-{i}.msgpack"]
            or point["state_sha256"] != hashes[f"state-{i}.npz"]
            or point["bitwise_roundtrip"] is not True
        ):
            raise ValueError("PPO checkpoint digest or roundtrip mismatch")
        if point["decisions"] != i * cfg["num_train_envs"] * cfg["num_steps"]:
            raise ValueError("PPO rollout size mismatch")
        if (
            "num_minibatches" in cfg
            and "update_epochs" in cfg
            and point["optimizer_steps"]
            != i * cfg["num_minibatches"] * cfg["update_epochs"]
        ):
            raise ValueError("PPO optimizer cadence mismatch")
        rows.append(
            {
                "update": i,
                "decisions": point["decisions"],
                "optimizer_steps": point["optimizer_steps"],
                "checkpoint/actor": 1,
                "checkpoint/full": 1,
            }
        )
    if complete and not prefix:
        rows[1].update(_numbers(data["completed_episode_means"], "train/"))
    timing = {
        k: data[k]
        for k in (
            "step_seconds",
            "compile_seconds",
            "compiled_bytes",
            "decisions_per_second",
            "peak_kib",
            "projected_training_days",
        )
        if k in data
    }
    rows[-1].update(_numbers(timing, "timing/"))
    if score is not None:
        if (
            not complete
            or score["update_sha256"] != hashes["update.json"]
            or any(score[k] != data[k] for k in ("level", "profile", "source"))
        ):
            raise ValueError("PPO evaluation provenance mismatch")
        for row, point, evaluated in zip(
            rows, points, score["checkpoints"], strict=True
        ):
            if (
                evaluated["update"] != point["update"]
                or evaluated["sha256"] != point["params_sha256"]
                or evaluated["decisions"] != point["decisions"]
            ):
                raise ValueError("PPO evaluation checkpoint mismatch")
            row.update(
                _numbers(
                    {
                        k: v
                        for k, v in evaluated.items()
                        if k not in ("update", "decisions")
                    },
                    "native/",
                )
            )
        cfg.update({k: score[k] for k in ("attempts", "evaluation_seed")})
    if prefix:
        by_update = {r["update"]:r for r in rows}
        for i, point in enumerate(data["history"], 1):
            if point["update"] != i or point["step_seconds"] <= 0:
                raise ValueError("Unexpected PPO prefix telemetry")
            row = by_update.setdefault(i, dict(update=i, decisions=i*cfg["num_steps"]*cfg["num_train_envs"],
                optimizer_steps=i*cfg["num_minibatches"]*cfg["update_epochs"]))
            row.update(_numbers(point["completed_episode_means"], "train/"))
            row.update(_numbers({key:point[key] for key in
                ("step_seconds","elapsed_seconds","update_seconds_total")}, "rollout/"))
        rows = [by_update[i] for i in range(end + 1)]
    return cfg, rows


def _family_ppo(folder, profile, family=None):
    suffix = f"-{family}" if family else ""
    run = _Run(folder, FIRST_PPO + "-" + profile + suffix)
    data = run.add("update.json")
    if (data["profile"], data["source"], data["platform"]) != (
        profile,
        "original",
        "cpu",
    ):
        raise ValueError("Wrong Kinetix CPU experiment")
    # The full Hydra record contains machine-specific paths. Only selected
    # scalar settings from the matching example can enter the catalog.
    base = folder.parent.parent if family else folder.parent
    settings = json.loads(_relative(base / "settings.json").read_text())["profiles"][profile]
    example = settings["example"]
    level = CPU_PPO_FAMILIES[family] if family else example["level"]
    scene = settings["scenes"][level] if family else example
    normalized = example["normalized"] | scene.get("normalized_delta", {})
    if (
        data["level"] != level
        or data["argv"] != scene["argv"]
        or normalized["train_levels_list"] != [level + ".json"]
        or normalized["eval_levels"] != [level + ".json"]
    ):
        raise ValueError("Wrong Kinetix configuration")
    run.add("state_schema.json")
    for i in (0, 1):
        run.add(f"model-{i}.msgpack")
        run.add(f"state-{i}.npz")
    for name in ("initial.json", "compile.json"):
        earlier = run.add(name)
        if earlier["level"] != level or earlier["checkpoints"] != data["checkpoints"][:1]:
            raise ValueError("Inconsistent PPO initial state")
    score = (
        run.add("original.json")
        if _relative(folder / "original.json").exists()
        else None
    )
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.files}
    cfg, rows = ppo_history(data, normalized, hashes, score)
    run.config.update(cfg)
    for row in rows:
        run.log(row["update"], row)
    run.summary.update(_numbers(rows[-1], "final/"))
    return run.result(FIRST_PPO, axis="rollout_update")


def _original(run, dense):
    # Upstream's raw config contains an absolute checkpoint_download_dir.
    # Whitelist scalar hyperparameters here and omit that file entirely.
    config = json.loads(_relative(run.folder / "config.json").read_text())
    run.save_config(
        config,
        "seed action_type observation_type lr initial_lr peak_lr gamma num_train_envs num_minibatches update_epochs num_updates total_timesteps dense_reward_scale",
    )
    run.summary.update(_numbers(run.add("initial.json")))
    for row in run.add("metrics.jsonl"):
        run.log(row["update"], row)
    if dense:
        for row in run.add("states.jsonl"):
            run.log(row["update"], row, "state/")
        run.add("state_schema.json")
    evaluation = run.add("evaluation.json")
    run.save_config(evaluation, "level attempts evaluation_seed")
    for row in evaluation["checkpoints"]:
        i = row["update"]
        name = f"model-{i}.msgpack"
        if dense and (run.folder / name).is_symlink():
            # The dense rerun deliberately reuses six byte-identical files.
            # Never pass a link to the uploader or follow an arbitrary target.
            canonical = run.folder.parent / "original-ppo" / name
            if (run.folder / name).readlink() != Path("../original-ppo") / name:
                raise ValueError("Unexpected dense checkpoint link")
            name = canonical.absolute()
        run.add(name, row["sha256"])
        run.log(i, row, "evaluation/")
    run.summary.update(_numbers(evaluation["checkpoints"][-1], "final/"))
    return run.result("kinetix-ppo", axis="rollout_update")


def _reinforce(run):
    data = run.add("training.json")
    run.add("policy_spec.json")
    run.add("episodes.json")
    run.save_config(data, "seed backend gamma network_parameters cadence")
    run.summary.update(_numbers(data))
    # A censored trailing batch produces no Adam step. The older file
    # suffixes count blocks of decisions, not optimizer updates.
    for row in data["batches"]:
        if "optimizer_step" in row:
            run.log(row["optimizer_step"], row, "train/")
    for row in data["checkpoints"]:
        for prefix in ("actor", "full"):
            if prefix + "_sha256" in row:
                run.add(
                    f"ckpt/{prefix}_{row['update']:06d}.npz", row[prefix + "_sha256"]
                )
    evaluation = run.add("evaluation.json")
    run.save_config(evaluation, "fresh_seed level")
    for stage in evaluation["stages"]:
        run.log(stage["optimizer_steps"], stage, "evaluation/")
    run.summary.update(_numbers(evaluation["stages"][-1]["fresh"], "final/fresh/"))
    return run.result("reinforce")


def _nablapo(run, kind):
    cfg = run.add("config.resolved.toml")
    run.save_config(cfg["task"], "family env")
    run.save_config(cfg["run"], "seed updates log_every")
    run.save_config(cfg["learner"], "num_envs gamma")
    if (run.folder / "run.jsonl").is_file():
        run.add("run.jsonl")
    # The learner logs the zero-based loop index after completing a step.
    for row in run.add("log.jsonl"):
        run.log(row["update"] + 1, row, "train/")
    diagnostic = kind.startswith(BRIDGE)
    if kind != BRIDGE + "release":
        run.add("policy_spec.json")
        if diagnostic:
            run.ckpts([0, 1])
            results = run.add("eval_bench_nominal.json")["results"]
            run.summary.update(_numbers(results["1"], "nominal/"))
            run.log(1, results["1"], "nominal/")
        else:
            run.add("config.json")
            run.ckpts([0, 64, 128], [128])
            if (run.folder / "ckpt/full_000064.npz").is_file():
                run.add("ckpt/full_000064.npz")
            evaluation = run.add("evaluation.json")
            run.summary.update(_numbers(evaluation))
            for stage, i in (("initial", 0), ("trained", cfg["run"]["updates"])):
                run.log(i, evaluation[stage], "evaluation/")
            if (run.folder / "original.json").is_file():
                original = run.add("original.json")
                for stage in ("initial", "trained"):
                    rows = [r for r in original if r["actor"] == stage]
                    if rows:
                        for key in ("score", "reward", "success"):
                            if key in rows[0]:
                                run.summary[f"original/{stage}/mean_{key}"] = sum(
                                    r[key] for r in rows
                                ) / len(rows)
    if diagnostic:
        run.summary["interrupted_after_first_log"] = kind.endswith("release")
    return run.result(
        "nablapo", "diagnostic" if diagnostic else "exploratory", "learner_update"
    )


def _epoch(run, kind):
    data = run.add("evaluation.json")
    run.save_config(
        data,
        "task seed backend method epochs horizon batch_size decision_limit training_horizon evaluation_horizon actor_parameters control_seed shuffle_seed base_index",
    )
    run.summary.update(
        _numbers({k: v for k, v in data.items() if isinstance(v, (bool, int, float))})
    )
    if kind != "entity-epoch":
        run.add("policy_spec.json")
    if kind == "edge-extension":
        run.ckpts([8])
    else:
        run.ckpts([0, 4, 8], [0, 4, 8])
    for row in data.get("curve", data.get("updates")):
        run.log(row.get("update", row.get("step")), row)
    if kind == "mixed-epoch":
        run.config.update(_numbers(data["seeds"], "seed/"))
        for i, row in data["development"].items():
            run.log(int(i), row["panel"], "dev/")
    if kind == "entity-epoch":
        run.summary.update(_numbers(data["development"]["metrics"]["all"], "dev/"))
    if kind in ("player-epoch", "level-epoch-example"):
        run.summary.update(_numbers(data["evaluation"], "evaluation/"))
        if (run.folder / "original.json").exists():
            run.add("original.json")
    return run.result("ppo")


def _panel(run):
    data = run.add("evaluation.json")
    run.save_config(data, "method")
    records = list(data["levels"].values())
    if not records or len(records) != data["count"]:
        raise ValueError("Missing per-level actors")
    for key, item in data["levels"].items():
        if not re.fullmatch("kinetix/[sml]/[a-zA-Z0-9_]+", key) or key != item["task"]:
            raise ValueError("Unexpected level key")
        run.add(f"{key}/policy_spec.json")
        run.add(f"{key}/ckpt/actor_{item['updates']:06d}.npz", item["actor_sha256"])
    # 74 independent fits. Their only common saved measurement is the final
    # checkpoint. Summing them into a fictitious 592-update run is misleading.
    (update,) = {r["updates"] for r in records}
    (seed,) = {r["seed"] for r in records}
    run.config.update(seed=seed, independent_fits=len(records))
    run.summary.update(_numbers({k: v for k, v in data.items() if k != "levels"}))
    if (run.folder / "original.json").exists():
        run.add("original.json")
    for stage in ("idle", "initial", "trained"):
        events = [r["evaluation"][stage]["event"] for r in records]
        run.log(
            update, {"wins": events.count(1), "hazards": events.count(-1)}, stage + "/"
        )
    return run.result("ppo-panel", axis="per_fit_final_update")


def _other(run, kind):
    if kind == "mistline-adaptation":
        d = run.add("results.json")
        run.summary.update(_numbers(d["summary"]))
        for row in run.add("curve.json"):
            i = row["decisions"]
            for arm in ("shared", "scratch"):
                run.add(f"{arm}/{i}.npz")
                run.log(i, row[arm], arm + "/")
        for arm, rows in d["training"].items():
            for row in rows:
                run.log(row["decisions"], row, arm + "/train/")
        return run.result("visual-adaptation", axis="target_decisions")
    d = run.add("evaluation.json")
    run.save_config(
        d,
        "method seed train_samples parameters batch_per_task updates_per_pretrain parameter_count parent_seed updates rate",
    )
    if kind == "pilot/craft":
        run.add("policy.npz")
        if (run.folder / "original.json").is_file():
            run.add("original.json")
        # playgrad.craft_train.fit has exactly 64 full-batch iterations.
        for stage, i in (("initial", 0), ("trained", 64)):
            run.log(
                i, {**d[stage], "loss": d["initial_loss" if i == 0 else "final_loss"]}
            )
        run.summary.update(_numbers(d))
        return run.result("imitation")
    if kind == "edge-fork":
        run.add("models.npz", d["artifacts"]["models.npz"])
        for row in d["rows"]:
            prefix = f"{row['method']}/{row['seed']}/"
            run.log(1, {"loss": row["first_loss"]}, prefix)
            run.log(d["updates"], {"loss": row["last_loss"]}, prefix)
        run.summary.update(_numbers(d["means"]))
        return run.result("edge-predictor")
    if kind == "visual":
        for model in ("student", "initial", "adapted", "scratch", "withheld"):
            run.add(model + ".npz")
        for row in run.add("curve.json"):
            run.log(row["updates"], row, row["stage"] + "/")
        run.summary.update(_numbers(d["scores"]))
        return run.result("visual-cloning", axis="within_stage_updates")
    if kind == "visual-native":
        fit = run.add("fit.json")
        run.save_config(fit, "seed parameters samples_per_task_per_update")
        for model in ("initial", "actor"):
            run.add(model + ".npz")
        for row in fit["curve"]:
            run.log(row["step"], row)
        run.summary.update(_numbers(d))
        return run.result("visual-cloning")
    raise ValueError("Unknown CPU recipe")


def _record(folder, kind, slug=None):
    run = _Run(folder, slug or kind.replace(BRIDGE, "bridge-").replace("/", "-"))
    if kind.startswith("original-ppo"):
        return _original(run, kind.endswith("dense"))
    if kind.startswith("critic-free/"):
        return _reinforce(run)
    if kind in PILOTS[:-1] or kind.startswith(BRIDGE):
        return _nablapo(run, kind)
    if kind in EPOCHS:
        return _epoch(run, kind)
    if kind == "level-epochs":
        return _panel(run)
    return _other(run, kind)


def records(root=Path("reports")):
    """Yield one record for each known fit present in a public report tree."""
    root = _relative(root)
    for kind in ROOTS:
        folder = _relative(root / kind)
        if folder.is_dir():
            yield _record(folder, kind)
    for profile in ("matched", "upstream"):
        folder = _relative(root / "official/families/ppo" / f"first-{profile}")
        if _relative(folder / "update.json").is_file():
            yield _family_ppo(folder, profile)
    for family in CPU_PPO_FAMILIES:
        folder = _relative(root / "official/families/ppo" / family / "cpu")
        if _relative(folder / "update.json").is_file():
            yield _family_ppo(folder, "matched", family)


def record(folder: Path):
    """Catalog a completed supervised local gamebench train/evaluate result."""
    if Path(folder).is_absolute():
        raise ValueError("Expected a workspace-relative training output folder")
    folder = _relative(folder)
    if (
        any(p.startswith(".") or PRIVATE.search(p) for p in folder.parts)
        or len(folder.parts) < 2
        or folder.parts[0] not in ("runs", "reports")
    ):
        raise ValueError(
            "Only CPU training outputs under runs/ or reports/ are supported"
        )
    terminal_path = _relative(folder / "terminal.json")
    if not terminal_path.is_file():
        raise ValueError("No supervisor result for this directory")
    raw = terminal_path.read_bytes()
    terminal = json.loads(raw)
    if terminal.get("status") != "completed" or terminal.get("returncode") != 0:
        raise ValueError("Incomplete gamebench run")
    command = terminal.get("command")
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(x, str) for x in command)
    ):
        raise ValueError("Missing local training command")
    if command[0] != "bash" and not re.fullmatch(
        r"python(?:3(?:\.\d+)?)?", Path(command[0]).name
    ):
        raise ValueError("Unknown local interpreter")
    match command:
        case ["bash", "scripts/session.sh", ("aim" | "thrust") as task, _, _]:
            kind = "pilot/" + task
        case [
            _,
            "-m",
            ("playgrad.craft_train" | "playgrad.aim2d_train") as module,
            _,
            _,
        ]:
            kind = "pilot/" + module.split(".")[1].removesuffix("_train")
        case [
            _,
            "-m",
            ("scripts.player_epoch" | "scripts.level_epoch") as module,
            _,
            "--worker",
            "--seed",
            _,
            *rest,
        ] if not rest or len(rest) == 2 and rest[0] == "--task":
            kind = (
                "player-epoch"
                if module == "scripts.player_epoch"
                else "level-epoch-example"
            )
        case _:
            raise ValueError("Unrecognized local training command")
    if folder == Path("reports") / kind:
        return _record(folder, kind)
    suffix = hashlib.sha256(folder.as_posix().encode() + b"\x00" + raw).hexdigest()[:16]
    return _record(folder, kind, kind.replace("/", "-") + "-" + suffix)
