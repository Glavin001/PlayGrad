"""Reconstruct historical PlayGrad settings from pinned Git objects, never running a learner."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

BASE = "36e747b7ac48589497549fbc61635e01c277c2cd"
PILOTS = "7d7f643bbccaadca1e7dfd2c2ebaf718ba82ef2c"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/official/legacy"
NABLA = "reports/official/nabla/cheetah-run.resolved.toml"
PPO = "reports/official/kinetix/release/ppo-h4.json"
SMALL = "reports/official/kinetix/release/h4-local.json"
SHAC = "upstream/NablaPO/baselines/configs/shac.toml"
SHAC_SHA = "ef8f02a7c2ee225fab1f2a1c97551be33bbafa64c2744d4262fe470b6c291c9d"
PPO_KEYS = {
    "num_envs": "num_train_envs",
    "horizon": "num_steps",
    "updates": "num_updates",
    "epochs": "update_epochs",
    "minibatches": "num_minibatches",
    "gamma": "gamma",
    "lam": "gae_lambda",
    "clip": "clip_eps",
    "lr": "lr",
    "grad_clip": "max_grad_norm",
    "value_coef": "vf_coef",
    "entropy_coef": "ent_coef",
}

# Source code categories are descriptive. The index deliberately includes diagnostic and scoring settings.
GROUPS = {
    "NablaPO adapter": """playgrad/agent playgrad/train playgrad/nabla playgrad/aim2d_train playgrad/gpu_task playgrad/family_task playgrad/shac scripts/native_trial scripts/dense_trial scripts/dense_checkpoint scripts/family_train scripts/family_dense scripts/gpu_worker scripts/critic_replay""",
    "continuous PPO": """playgrad/ppo scripts/family_ppo scripts/ppo_audit""",
    "Kinetix PPO": """reference/kinetix_ppo reference/kinetix_ppo_state reference/kinetix_ppo_eval scripts/kinetix_ppo_dense""",
    "score function": """scripts/h4_reinforce scripts/h4_reinforce_audit""",
    "single epoch": """playgrad/entity_epoch playgrad/entity_policy playgrad/level_epoch playgrad/mixed playgrad/player_epoch playgrad/player_policy playgrad/task_lane scripts/entity_epoch scripts/level_epoch scripts/mixed_epoch scripts/player_epoch scripts/edge_extension playgrad/edge_task""",
    "visual and Player-1": """playgrad/aim playgrad/aim2d playgrad/craft_train playgrad/mistline_ppo playgrad/visual_train playgrad/visual_loop playgrad/visual_policy scripts/visual_fit scripts/visual_loop scripts/visual_physics scripts/visual_transfer scripts/mistline scripts/mistline_adapt""",
    "fork diagnostic": """scripts/edge_fork playgrad/edge_fork""",
    "diagnostic only": """scripts/arm_diagnostic scripts/critic_batch scripts/critic_direction scripts/critic_historical scripts/critic_updates scripts/critic_lr scripts/h4_critic_wiring scripts/h4_critic_eval scripts/projected_steps scripts/windows playgrad/windows reference/critic_direction reference/critic_historical reference/critic_updates reference/h4_critic reference/h4_critic_scalar""",
    "evaluation": """playgrad/evaluate playgrad/research playgrad/inference playgrad/probes playgrad/qualification scripts/bench_eval scripts/closed_eval scripts/dense_summary scripts/family_summary scripts/h4_accept scripts/h4_select scripts/lr_comparison scripts/native_results scripts/phase2 scripts/ppo_device scripts/kinetix_sfl_report scripts/positive_controls scripts/positive_sfl scripts/play_selected scripts/rescore reference/dmc_cheetah reference/entity_epoch reference/family_dense reference/family_eval reference/h4_curve reference/h4_dense reference/h4_selected reference/kinetix_sfl_port reference/kinetix_sfl_prefix reference/level_epoch reference/player_epoch reference/player_domains reference/player_epoch_browser reference/positive_controls reference/positive_sfl reference/ppo_device_check reference/ppo_device_export reference/validate""",
}
SHELL = [
    "pilot",
    "session",
    "kinetix-ppo",
    "kinetix-ppo-dense",
    "kinetix-ppo-eval",
    "native-score",
    "dense-score",
    "dense-family-score",
    "family_original",
    "kinetix_sfl",
    "kinetix_sfl_run",
    "kinetix_sfl_port",
    "positive-controls",
    "positive_sfl",
    "score-motor",
]


def check(cond, reason):
    if not cond:
        raise ValueError(reason)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def git(*args, data=None):
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, input=data, stdout=subprocess.PIPE
    ).stdout


def objects(keys):
    """Fetch only named immutable blobs, in one read-only Git process."""
    keys = sorted(set(keys))
    raw = git("cat-file", "--batch", data="".join(f"{rev}:{path}\n" for rev, path in keys).encode())
    result = {}
    offset = 0
    for key in keys:
        stop = raw.index(b"\n", offset)
        header = raw[offset:stop].split()
        check(len(header) == 3 and header[1] == b"blob", f"missing Git blob {key}")
        size = int(header[-1])
        result[key] = raw[stop + 1 : stop + size + 1]
        offset = stop + size + 2
    return result


def flatten(data, prefix=""):
    for k, v in data.items():
        if isinstance(v, dict):
            yield from flatten(v, f"{prefix}{k}.")
        else:
            yield prefix + k, v


def lines(text, fmt):
    """Locate keys in the archived TOML or JSON without using present-day script defaults."""
    out = {}
    prefix = ""
    for no, line in enumerate(text.splitlines(), 1):
        if fmt == "toml":
            if line.startswith("["):
                prefix = line.strip("[]") + "."
            elif "=" in line and not line.startswith("#"):
                out[prefix + line.partition("=")[0].strip()] = no
        else:
            m = re.match(r'^\s*"([^"]+)":', line)
            if m:
                out.setdefault(m[1], no)
    return out


def reason(key, method):
    if key.startswith("task."):
        return "Task adapter or actuator interface"
    if key.startswith("eval."):
        return "Scored externally, no built-in nominal benchmark"
    if key.startswith("run.") or key in (
        "num_envs",
        "updates",
        "resume_at",
        "num_updates",
        "num_train_envs",
        "total_timesteps",
        "learner.num_envs",
    ):
        return "Local exposure, seed, logging or restore protocol"
    if key.startswith("learner.ema"):
        return "Inherited code default, live actor"
    if key.startswith("learner.targets") and method == "direct":
        return "Action-target path disabled"
    if key.startswith(("learner.actor.", "learner.critic.")):
        return "Local compact state policy and critic"
    if key.startswith("sampler"):
        return "Adapter reset-pool refresh"
    if method == "kinetix":
        return "Hydra override or derived run metadata"
    if method == "PPO":
        return "Local continuous-action control"
    if key.startswith("learner.window"):
        return "Local rollout and gradient choices"
    if key.startswith("learner.schedule"):
        return "Local optimization schedule"
    return "Local experimental setting, no paper attribution"


def rows_of_config(text, official, kinetix):
    d = json.loads(text)
    v = d.get("values", {})
    line = lines(text, "json")
    if "nablapo" in d:
        method = "NablaPO" if v["learner.targets.enabled"] else "direct"
        settings = v
        baseline = official
        layers = d["layers"]
        check(settings.keys() == layers.keys(), "layer coverage")
    elif "ppo" in d:
        method = "PPO"
        settings = {**v, **d["ppo"]}
        baseline = {k: kinetix[name] for k, name in PPO_KEYS.items()}
        layers = {}
    else:
        method = "kinetix"
        settings = d
        baseline = kinetix
        layers = {}
    changes = {}
    for key, value in sorted(settings.items()):
        if key in baseline and baseline[key] == value:
            continue
        changes[key] = [
            line[key],
            value,
            baseline.get(key),
            layers.get(key, "record"),
            reason(key, method),
        ]
    return method, settings, changes, sorted(baseline.keys() - settings.keys())


def reward_site(code):
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef) and node.name == "reward":
            return {
                "lines": [node.lineno, node.end_lineno],
                "source": ast.get_source_segment(code, node),
            }
    raise ValueError("no reward method")


def config_inventory(paths):
    configs = [f for f in paths if f.endswith("/config.json") and f.startswith("reports/")]
    check(len(configs) == 49, "unexpected archive inventory")
    dirs = sorted(str(Path(f).parent) for f in configs)
    receipts = {}
    needed = {NABLA, PPO, SMALL}
    for d in dirs:
        for name in [
            "config.json",
            "run.jsonl",
            "DONE",
            "training.json",
            "resume.json",
            "trial.json",
            "policy_spec.json",
            "initial.json",
            "metrics.jsonl",
            "log.jsonl",
        ]:
            if (f := f"{d}/{name}") in paths:
                needed.add(f)
        if d.startswith("reports/modal/"):
            file = str(Path(d).parent / "reservation.json")
            receipts[d] = file
            needed.add(file)
    files = {f: b for (_, f), b in objects([(BASE, f) for f in needed]).items()}
    for name, blob in files.items():
        check((ROOT / name).read_bytes() == blob, f"archived evidence changed: {name}")
    return dirs, files, {d: json.loads(files[f])["plan"] for d, f in receipts.items()}


def archive(dirs, files, plans):
    nominal = dict(flatten(tomllib.loads(files[NABLA].decode())))
    nominal.pop("techniques")
    nominal["run.out"] = ""
    release = json.loads(files[PPO])["normalized"]
    small = json.loads(files[SMALL])["normalized"]
    tracking = (ROOT / SHAC).read_bytes()
    check(sha(tracking) == SHAC_SHA, "tracking baseline changed")
    tracking_lines = lines(tracking.decode(), "toml")
    direct = dict(flatten(tomllib.loads(tracking.decode())))
    snapshots = {}
    overrides = defaultdict(list)
    for d in dirs:
        directory = Path(d)
        tag = directory.parent.name if d in plans else directory.name
        text = files[f"{d}/config.json"].decode()
        data = json.loads(text)
        method, cfg, diffs, missing = rows_of_config(text, nominal, release)
        if method == "kinetix":
            check(
                all(cfg.get(k) == v for k, v in small.items())
                and set(cfg) - set(small) == {"random_hash", "log_save_path"},
                "Kinetix local profile mismatch",
            )
        for key, (line, val, base, layer, note) in diffs.items():
            overrides[(method, key, json.dumps(val), json.dumps(base), layer, note)].append(
                f"{tag}:{line}"
            )
        if method == "direct":
            locations = lines(text, "json")
            for key, val in direct.items():
                if key in cfg:
                    overrides[
                        (
                            "direct vs tracking",
                            key,
                            json.dumps(cfg[key]),
                            json.dumps(val),
                            f"{SHAC}:{tracking_lines[key]}",
                            "Explicit tracking baseline fields only",
                        )
                    ].append(f"{tag}:{locations[key]}")

        def more(name, default=None, d=d):
            raw = files.get(f"{d}/{name}")
            return json.loads(raw) if raw else default

        logs = [json.loads(row) for row in files.get(f"{d}/run.jsonl", b"").splitlines()]
        plan = plans.get(d, {})
        job = plan.get("jobs", [{}])[0]
        replay = job.get("check") == "control-score"
        completion = more("DONE")
        training = more("training.json", {})
        if method == "PPO":
            completion = training.get("updates")
        if method == "kinetix":
            metrics = [json.loads(line) for line in files[f"{d}/metrics.jsonl"].splitlines()]
            completion = metrics[-1]["update"]
            check(
                [m["update"] for m in metrics] == list(range(1, cfg["num_updates"] + 1)),
                "Kinetix training gaps",
            )
            check(metrics[-1]["decisions"] == cfg["total_timesteps"], "Kinetix decision count")
        task = logs[0]["task"] if logs else data.get("task", {})
        env = task.get("env", cfg.get("task.env", "s/h4_thrust_aim"))
        if replay:
            objective = "score replay"
        elif method == "kinetix":
            objective = "Kinetix release PPO"
        elif env == "cheetah-run":
            objective = "bench smoke"
        elif d.startswith("reports/pilot/"):
            objective = "single-step surrogate"
        elif "objective" in task:
            objective = task["objective"]
        else:
            objective = "alignment proxy" if env == "thrust" else "progress proxy"
        rev = plan.get("base_revision", PILOTS if d.startswith("reports/pilot/") else BASE)
        row = {
            "path": d,
            "revision": rev,
            "config_sha256": sha(text.encode()),
            "method": method,
            "env": env,
            "objective": objective,
            "check": job.get("check"),
            "engine": task.get("physics"),
            "reward_scale": task.get("dense_reward_scale", cfg.get("dense_reward_scale")),
            "seed": cfg.get("run.seed", cfg.get("seed")),
            "fields": len(cfg),
            "changed_or_local": len(diffs),
            "absent": missing,
            "configured_updates": cfg.get(
                "run.updates", cfg.get("updates", cfg.get("num_updates"))
            ),
            "budget_stages": [r["budget"]["updates"] for r in logs],
            "resumed": len(logs) > 1 or bool(training.get("resumed_at")),
            "completed_updates": completion,
            "worlds": cfg.get("learner.num_envs", cfg.get("num_envs", cfg.get("num_train_envs"))),
            "horizon": cfg.get("learner.window.horizon", cfg.get("horizon", cfg.get("num_steps"))),
        }
        if completion is not None:
            row["decisions"] = completion * row["worlds"] * row["horizon"]
        check((completion is None) == replay, f"unclassified receipt: {tag}")
        if logs:
            check(logs[-1]["budget"]["updates"] == completion, f"wrong final budget: {tag}")
            training_logs = [json.loads(line) for line in files[f"{d}/log.jsonl"].splitlines()]
            row["last_log"] = {k: training_logs[-1][k] for k in ("update", "env_steps")}
            check(row["last_log"]["env_steps"] <= row["decisions"], "log exceeds budget")
        if method == "PPO":
            check(training["transitions"] == row["decisions"], "PPO transitions")
        network = more("policy_spec.json", {}).get("network")
        if network:
            row["network"] = network
        if replay:
            row["reuses"] = "h4-control-003"
            check(
                files[f"{d}/config.json"] == files["reports/modal/h4-control-003/task/config.json"],
                "replay config",
            )
            snapshots[tag] = row
            continue
        if method in ("NablaPO", "direct"):
            row.update(
                actor="ema" if cfg["learner.ema.decay"] else "live",
                precision=cfg["learner.actor.precision"],
                rate=cfg["learner.targets.lr"] if method == "NablaPO" else cfg["learner.optim.lr"],
                actor_steps_per_update=cfg["learner.targets.steps"] if method == "NablaPO" else 1,
                critic_steps_per_update=cfg["learner.critic.epochs"]
                * cfg["learner.critic.minibatches"],
            )
        elif method == "PPO":
            row.update(rate=cfg["lr"], actor_steps_per_update=cfg["epochs"] * cfg["minibatches"])
        else:
            row.update(
                rate=cfg["lr"], actor_steps_per_update=cfg["update_epochs"] * cfg["num_minibatches"]
            )
        snapshots[tag] = row
    return snapshots, overrides


def source_index(path, code):
    """Static setting sites. Keep expressions when effective values depend on a call or task."""
    if path.endswith(".toml"):
        source = lines(code, "toml")
        for name, value in flatten(tomllib.loads(code)):
            yield source[name], "TOML", name, json.dumps(value)
        return
    if path.endswith(".sh"):
        for i, text in enumerate(code.splitlines(), 1):
            if text and not text.startswith("#"):
                yield i, "shell", "command", text.strip()
        return
    if path.endswith(".json"):
        loc = lines(code, "json")
        for name, val in json.loads(code).items():
            yield loc[name], "protocol", name, json.dumps(val)
        return
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            args = node.args
            pos = args.posonlyargs + args.args
            for key, default in [
                *zip(pos[len(pos) - len(args.defaults) :], args.defaults),
                *zip(args.kwonlyargs, args.kw_defaults),
            ]:
                if default is not None:
                    yield default.lineno, "default", f"{node.name}.{key.arg}", ast.unparse(default)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if node.value is None:
                continue
            name = ast.unparse(target)
            val = ast.unparse(node.value)
            if (node.col_offset == 0 or name.isupper() or isinstance(node, ast.AnnAssign)) and len(
                val
            ) < 1500:
                yield node.lineno, "binding", name, val
            elif (
                re.search(
                    r"\b(seed|steps?|updates?|batch|n|horizon|gamma|lr|rate|delta|sigma|adv|rew(ard)?|loss|clip|epsilon|alpha|index|weight|scale|epochs?|bounds?|limits?|interval|stops?|total|mid|budget|count|cases|offset|optimizer|cap|window|panel|norm|mask|r|t|objective|value|sigma|entropy|moment|variance|grad|a)\b",
                    name,
                    re.IGNORECASE,
                )
                and re.search(r"\d", val)
                and len(val) < 420
            ):
                yield (
                    node.lineno,
                    "expression",
                    name,
                    ast.unparse(node) if isinstance(node, ast.AugAssign) else val,
                )
        elif isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name.endswith(".add_argument"):
                keys = {k.arg: ast.unparse(k.value) for k in node.keywords}
                yield (
                    node.lineno,
                    "CLI",
                    ast.unparse(node.args[0]),
                    keys.get(
                        "default",
                        "required"
                        if keys.get("required")
                        else keys.get(
                            "action",
                            "None"
                            if ast.unparse(node.args[0]).strip("'").startswith("-")
                            else "positional",
                        ),
                    ),
                )
            elif re.search(
                r"(^|\.)(ActorSpec|adam|adamw|scale_by_adam|cosine_decay_schedule|clip_by_global_norm|fori_loop|gae|clipped_loss|normalise_config|compose|replace|make_train|opt|linspace)$",
                name,
            ):
                yield node.lineno, "call", name, ast.unparse(node)
            elif name in (
                "range",
                "jax.random.PRNGKey",
                "np.random.default_rng",
                "jnp.arange",
                "np.arange",
                "rng.integers",
            ) and any(
                isinstance(v, ast.Constant) and isinstance(v.value, (float, int)) and v.value > 2
                for v in node.args
            ):
                yield node.lineno, "sampling", name, ast.unparse(node)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and re.match(
                r"^(learner|task|run|eval|sampler|learning|misc|model|train_levels)[.=].*=",
                node.value,
            )
        ):
            yield (
                node.lineno,
                "override",
                node.value.partition("=")[0],
                node.value.partition("=")[2] or "(runtime)",
            )


def lineage(paths, plans, snapshots):
    """Require complete bundle source identity. Keep per-revision code when defaults changed."""
    modules = {
        f"{name}.py": category for category, names in GROUPS.items() for name in names.split()
    }
    modules.update({f"scripts/{name}.sh": "local launcher" for name in SHELL})
    modules.update(
        {
            p: "visual and Player-1"
            for p in (
                "reports/mistline-adaptation/ppo-original.py.txt",
                "scenarios/mistline/protocol.json",
                "scenarios/mistline-adaptation/protocol.json",
            )
        }
    )
    modules.update({f: "TOML" for f in paths if f.startswith("configs/") and f.endswith(".toml")})
    check(not set(modules) - paths, f"untracked: {set(modules) - paths}")
    recorded = {}
    for plan in plans.values():
        for filename, value in plan["files"].items():
            if filename.endswith((".py", ".toml")):
                key = (plan["base_revision"], filename)
                check(recorded.setdefault(key, value) == value, "inconsistent reservation")
    code = objects(
        [
            *recorded,
            *[(BASE, f) for f in modules],
            *[
                (PILOTS, f)
                for f in (
                    "playgrad/nabla.py",
                    "playgrad/aim2d_train.py",
                    "playgrad/train.py",
                    "configs/small.toml",
                )
            ],
        ]
    )
    for key, digest in recorded.items():
        check(sha(code[key]) == digest, f"reservation source differs {key}")
    versions = defaultdict(list)
    indexed = {}
    rewards = {}
    for (rev, name), blob in sorted(code.items()):
        if name not in modules:
            continue
        data = blob.decode()
        key = (name, sha(blob))
        versions[key].append(rev)
        if key in indexed:
            continue
        indexed[key] = list(source_index(name, data))
        if name in ("playgrad/gpu_task.py", "playgrad/nabla.py", "playgrad/family_task.py"):
            rewards[sha(blob)] = {"file": name, **reward_site(data)}
    for row in snapshots.values():
        objective = row["objective"]
        if objective in ("Kinetix release PPO", "bench smoke", "score replay"):
            continue
        file = (
            "playgrad/nabla.py"
            if objective == "single-step surrogate"
            else "playgrad/gpu_task.py"
            if row["env"] == "thrust"
            else "playgrad/family_task.py"
        )
        digest = sha(code[(row["revision"], file)])
        row["reward_source"] = digest
        if "super().reward" in rewards[digest]["source"]:
            row["inherited_reward_source"] = sha(code[(row["revision"], "playgrad/gpu_task.py")])
        if objective == "kinetix_native":
            check(
                "state.scene.reward"
                in rewards[row.get("inherited_reward_source", digest)]["source"],
                "missing native reward",
            )
        else:
            check(
                ("progress" if objective == "progress proxy" else "alignment")
                in rewards[digest]["source"],
                "unexpected proxy",
            )
    source_rows = []
    refs = []
    for (name, digest), revs in sorted(versions.items()):
        tag = digest[:12]
        refs.append({"id": tag, "file": name, "sha256": digest, "commits": revs})
        for no, kind, key, val in sorted(indexed[(name, digest)]):
            source_rows.append((modules[name], tag, f"{name}:{no}", kind, key, val))
    return {
        "source_count": len(modules),
        "reservation_files_verified": len(recorded),
        "sources": refs,
        "rewards": rewards,
    }, source_rows


# Small runtime records complement scripts whose output did not use a common config format.
LOCAL = {
    "four-task imitation": "visual/evaluation.json",
    "fork diagnostic": "edge-fork/evaluation.json",
    "craft recipe supervision": "pilot/craft/evaluation.json",
    "mixed PPO": "mixed-epoch/evaluation.json",
    "single level PPO": "level-epochs/evaluation.json",
    "entity PPO": "entity-epoch/evaluation.json",
    "Player-1 PPO": "player-epoch/evaluation.json",
    "ball-edge PPO": "edge-extension/evaluation.json",
    "H4 REINFORCE": "critic-free/dense/training.json",
    "RGB imitation": "visual-native/fit.json",
    "adaptation": "mistline-adaptation/results.json",
}


def local_records():
    records = {}
    for (rev, path), blob in objects([(BASE, "reports/" + p) for p in LOCAL.values()]).items():
        check((ROOT / path).read_bytes() == blob, f"local evidence changed: {path}")
        d = json.loads(blob)
        scalar = {
            k: v
            for k, v in d.items()
            if isinstance(v, (int, float, str, bool)) and len(str(v)) <= 140
        }
        records[path] = {
            "sha256": sha(blob),
            "fields": scalar,
            "scope": next(k for k, v in LOCAL.items() if path == "reports/" + v),
        }
    return records


def tabulate(path, columns, rows):
    with path.open("w", newline="") as file:
        writer = csv.writer(file, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def generate(out):
    paths = set(git("ls-tree", "-r", "--name-only", BASE).decode().splitlines())
    dirs, files, plans = config_inventory(paths)
    snapshots, deltas = archive(dirs, files, plans)
    sources, code = lineage(paths, plans, snapshots)
    report = {
        "archive_revision": BASE,
        "references": {SHAC: SHAC_SHA, **{name: sha(files[name]) for name in (NABLA, PPO, SMALL)}},
        "run_counts": dict(Counter(row["objective"] for row in snapshots.values())),
        "config_count": len(snapshots),
        "training_config_count": sum(
            v["completed_updates"] is not None for v in snapshots.values()
        ),
        "reservation_count": len(plans),
        "code_sites": len(code),
        "runs": snapshots,
        "additional_records": local_records(),
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, data in (("archive", report), ("sources", sources)):
        (out / f"{name}.json").write_text(
            json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    tabulate(
        out / "differences.tsv",
        [
            "learner",
            "key",
            "recorded_json",
            "reference_json",
            "layer",
            "interpretation",
            "run:config_line",
        ],
        [(*keys, ", ".join(tags)) for keys, tags in sorted(deltas.items())],
    )
    tabulate(
        out / "settings.tsv",
        ["scope", "source_id", "file:line", "kind", "name", "value_or_expression"],
        code,
    )
    columns = [
        "method",
        "objective",
        "env",
        "seed",
        "worlds",
        "horizon",
        "configured_updates",
        "completed_updates",
        "decisions",
        "resumed",
        "rate",
        "actor_steps_per_update",
        "reward_scale",
        "revision",
        "path",
    ]
    tabulate(
        out / "runs.tsv",
        ["run", *columns],
        [[name, *[row.get(k) for k in columns]] for name, row in sorted(snapshots.items())],
    )
    return {k: v for k, v in report.items() if k not in ("runs", "additional_records")}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    print(json.dumps(generate(p.parse_args().out), indent=2))
