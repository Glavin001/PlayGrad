"""Offline inventory of historical GPU training and associated independent evaluations.

Use records() for the archive or record(Path("runs/modal-ledger") / name) for
one retrieved run. No SDK, model deserialization, network or credential access.
History update N means N completed updates, including reset at zero when saved.
"""

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.wandb_local import FIRST_PPO, _check, _check_arrays, ppo_history

RELEASE = {"bench-official", "bench-transfer", "boundary-transfer", "boundary-control"}
PILOTS = {
    FIRST_PPO, "kinetix-ppo-prefix", "kinetix-jax2d-prefix",
    "integration-smoke",
    "control-score",
    "critic-replay",
    "family-train",
    "dense-lr",
    *(
        f"{kind}-{method}"
        for kind in ("matched", "native", "dense", "family-dense")
        for method in ("nablapo", "shac", "ppo")
    ),
}
# Full-match relative names only. Device metadata, arbitrary stdout, submission
# instructions, launcher IDs, source and unrelated checkpoints are never staged.
DEVICE = re.compile(
    r"feedback/(?:selection\.json|result\.json|\d{6}\.npz)|"
    r"evaluation\.json|directions/direction_\d+\.(?:json|npz)|"
    r"(?:task|bench|control)/(?:ckpt/(?:actor|full)_\d+\.npz|config\.resolved\.toml|"
    r"(?:log|run|updates)\.jsonl|windows\.npz|"
    r"(?:policy_spec|config|metrics|history|dense|training|trial|gradients|resume|"
    r"eval_bench_nominal|nabla_cuda(?:-initial|-trained)?)\.json)"
)
PPO_ROOT = re.compile(
    r"(?:evaluation|initial|compile|update|state_schema|effective)\.json|"
    r"model-[01]\.msgpack|state-[01]\.npz"
)
PREFIX_EXTRA = {"progress.json"} | {
    f"{name}-{n}.{ext}" for n in (*range(64,762,64),762)
    for name, ext in (("model","msgpack"),("state","npz"))
}
LOCAL = re.compile(
    r"task/(?:(?:mujoco_cpu|original)(?:-initial|-trained|-update-\d+)?|curve/(?:native-curve|original))\.json"
)
RESULTS = re.compile(
    r"(?:comparison|native-curve|transfer-gap|original|verified)\.json|policy/(?:actor\.npz|policy_spec\.json)|"
    r"\d{6}/native\.(?:json|npz)"
)
PORTABLE = re.compile(r"(?:actor|example)\.npz|(?:policy_spec|timing)\.json")
DRIFT = re.compile(r"drift\.json|\d{6}\.npz")
SECRET = re.compile(
    rb"://|/users/|/home/|api[_-]?key|credentials?|password|secret|bearer |"
    rb"(?:access|auth|modal)[_-]?token|authorization|app[_-]?id|\b(?:ap|fc|im|ta|st|us|cs)-[a-z0-9]{8,}"
)


def _safe(path):
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f"Unsafe archive path {path}")
    return path


def _json(path, default=None):
    return json.loads(path.read_bytes()) if path.is_file() else default


def _files(folder, pattern):
    if _safe(folder).is_dir():
        for p in folder.rglob("*"):
            if pattern.fullmatch(p.relative_to(folder).as_posix()) and _safe(p).is_file():
                yield p


def _inventory(folder, root, receipt, *, ppo=False, prefix=False):
    name = folder.name
    files = [folder / "receipt.json"]
    hashes = receipt["hashes"]
    for rel, expected in hashes.items():
        if (PPO_ROOT if ppo else DEVICE).fullmatch(rel) or (prefix and rel in PREFIX_EXTRA):
            p = _safe(folder / rel)
            if hashlib.sha256(p.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Unverified device output {rel}")
            if ppo and p.suffix == ".npz":
                _check_arrays(p)
            if ppo and p.suffix == ".json":
                _check(_json(p))
            files.append(p)
    if ppo:
        for output in ("original.json", "simulator.json"):
            path = _safe(root / "official/results" / name / output)
            if path.is_file():
                _check(_json(path))
                files.append(path)
    else:
        files.extend(_files(folder, LOCAL))
        if name in ("transfer-walker-001", "transfer-halfcheetah-001") and receipt["status"] == "timed_out":
            replay = folder.with_name(name.replace("transfer-", "frozen-", 1))
            if (replay / "receipt.json").exists() and folder.parent == root / "modal":
                from scripts.family_archive import sources
                verified, second = sources(folder)
                files.append(_safe(verified / "receipt.json"))
                for rel, expected in second["hashes"].items():
                    if rel.startswith("feedback/") and DEVICE.fullmatch(rel):
                        path = _safe(verified / rel)
                        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                            raise ValueError("Unverified frozen output")
                        files.append(path)
        for area, pattern in (("results", RESULTS), ("portable", PORTABLE), ("drift", DRIFT)):
            files.extend(_files(root / "official" / area / name, pattern))
    panel = None
    if not ppo and name.startswith("dense-"):
        panel = root / "dense" / name.removeprefix("dense-") / "dense.json"
    elif not ppo and name == "critic-replay-001":
        panel = root / "critic-audit/dense.json"
        files.extend(
            _files(
                root / "critic-direction/replay",
                re.compile(r"original_\d+\.(?:json|npz)|panel\.csv"),
            )
        )
    if panel and _safe(panel).is_file():
        files.append(panel)
    # Fail closed if future text output contains sensitive data. NPZ files are
    # selected by the receipt or by the exact local evaluation layout only.
    for p in files:
        if p.suffix not in (".npz", ".msgpack") and SECRET.search(p.read_bytes().lower()):
            raise ValueError(f"Unexpected sensitive or executable text in {p}")
    return sorted(files), panel


def _numbers(values):
    return {
        k: int(v) if isinstance(v, bool) else v
        for k, v in values.items()
        if k != "update"
        and isinstance(v, (float, int))
        and math.isfinite(v)
        and re.fullmatch(r"[A-Za-z][A-Za-z0-9_/.-]*", k)
    }


def _config(data):
    values = dict(data.get("values", {}))
    values.update({"ppo." + k: v for k, v in data.get("ppo", {}).items()})
    if "nablapo" in data:
        values["nablapo"] = data["nablapo"]
    config = {}
    for key, val in values.items():
        if not re.fullmatch(
            r"(?:(?:task|learner|sampler|wm|run|eval|ppo)\.[a-z0-9_.]+|nablapo)", key
        ):
            continue
        if key in ("task.package", "task.fixtures", "run.out"):
            continue
        if isinstance(val, list) and all(isinstance(x, (int, float)) for x in val):
            val = json.dumps(val, separators=(",", ":"), allow_nan=False)
        if isinstance(val, str):
            if not re.fullmatch(r"(?:[a-zA-Z0-9_.-]*|[sml]/[a-z0-9_]+|\[[0-9e.,+-]*\])", val):
                continue
        elif not isinstance(val, (float, int)) or not math.isfinite(val):
            continue
        config[key] = val
    return config


def _timeline(files, folder, hashes, root, panel, config):
    rows = defaultdict(dict)

    def add(n, namespace, values):
        rows[n].update({namespace + k: v for k, v in _numbers(values).items()})

    def read(p, default=None):
        return _json(p) if p in files else default

    def check_actor(n, digest, snapshot=None):
        filename = snapshot or f"actor_{n:06d}.npz"
        if digest != hashes.get(f"{main}/ckpt/{filename}") or not digest:
            raise ValueError(f"Evaluation snapshot mismatch at update {n}")

    areas = {
        p.relative_to(folder).parts[0]
        for p in files
        if p.is_relative_to(folder)
        and p.relative_to(folder).parts[0] in ("task", "bench", "control")
    }
    main = "bench" if "bench" in areas else "task" if "task" in areas else "control"
    for area in sorted(areas):
        base = folder / area
        prefix = "" if area == main else area + "/"
        data = read(base / "config.json", {})
        cfg = _config(data)
        config.update({prefix.replace("/", ".") + k: v for k, v in cfg.items()})
        for p in files:
            if p.parent == base / "ckpt":
                kind, index = p.stem.split("_")
                rows[int(index)][prefix + "checkpoint/" + kind] = 1
        # The NablaPO JSONL uses a zero-based optimization index. Both PPO
        # metrics and EMA evaluation rows already use completed update counts.
        for name in ("metrics.json", "log.jsonl", "updates.jsonl"):
            p = base / name
            if p not in files:
                continue
            logs = read(p) if p.suffix == ".json" else map(json.loads, p.read_bytes().splitlines())
            for item in logs:
                n = item["update"] + int(name == "log.jsonl")
                add(n, prefix + "train/", item)
                if "env_steps" in item:
                    rows[n][prefix + "env_steps"] = item["env_steps"]
        for n, values in read(base / "eval_bench_nominal.json", {}).get("results", {}).items():
            add(int(n), prefix + "nominal/", values)
        end = cfg.get("run.updates", max(rows, default=0))
        for source in ("nabla_cuda", "mujoco_cpu", "original"):
            data = read(base / (source + ".json"), {})
            label = prefix + ("native/" if source == "original" else source + "/")
            if isinstance(data, list):
                for stage, n in (("initial", 0), ("trained", end)):
                    batch = [s for s in data if s["actor"] == stage]
                    if batch:
                        add(
                            n,
                            label,
                            {
                                "trials": len(batch),
                                "successes": sum(x["success"] for x in batch),
                                "average_score": mean(x["score"] for x in batch),
                                "average_steps": mean(x["steps"] for x in batch),
                            },
                        )
            else:
                for k, v in data.items():
                    if k in ("initial", "trained") or re.fullmatch(r"update-\d+", k):
                        n = (
                            int(k[7:])
                            if k.startswith("update-")
                            else (0 if k == "initial" else end)
                        )
                        add(n, label, v)
        batch = cfg.get("learner.num_envs", cfg.get("ppo.num_envs", 0))
        horizon = cfg.get("learner.window.horizon", cfg.get("ppo.horizon", 0))
        if batch and horizon:
            for n in rows:
                if any(
                    key.startswith((prefix + "checkpoint/", prefix + "nominal/")) for key in rows[n]
                ):
                    rows[n].setdefault(prefix + "env_steps", n * batch * horizon)

    for path in (folder / "task/curve/native-curve.json", panel):
        for stage in read(path, {}).get("stages", []):
            n = stage["update"]
            check_actor(
                n, stage.get("snapshot_sha256", stage.get("actor_sha256")), stage.get("snapshot")
            )
            for label in ("fresh", "development", "all", "canonical"):
                v = stage.get(label)
                if isinstance(v, dict):
                    add(n, "native/" + label + "_", v)
                elif isinstance(v, bool):
                    add(n, "native/", {label: v})
    replay = folder.with_name(folder.name.replace("transfer-", "frozen-", 1))
    if replay != folder and replay / "feedback/result.json" in files:
        hashes = {**hashes, **{p: value for p,value in read(replay / "receipt.json")["hashes"].items()
                                if p.startswith("feedback/")}}
    else:
        replay = folder
    for entry in read(replay / "feedback/result.json", {}).get("rows", []):
        n = entry["update"]
        check_actor(n, entry["actor"])
        if hashes.get(f"feedback/{n:06d}.npz") != entry["trace"] or not entry["trace"]:
            raise ValueError(f"Frozen simulator trajectory mismatch at update {n}")
        add(n, "feedback/", entry)
        rows[n]["feedback/event"] = {"goal": 1, "hazard": -1, "timeout": 0}[entry["event"]]
    official = root / "official/results" / folder.name
    for entry in read(official / "native-curve.json", {}).get("rows", []):
        n = entry["update"]
        check_actor(n, entry["actor"])
        add(n, "native/", entry)
        rows[n]["native/event"] = {"goal": 1, "hazard": -1, "timeout": 0}[entry["event"]]
    original = read(official / "original.json")
    if original:
        n = original["provenance"]["update"]
        check_actor(n, original["provenance"]["checkpoint_sha256"])
        add(
            n,
            "native/",
            {
                "return": original["mean_return"],
                "episodes": original["episodes"],
                "warnings": len(original.get("warnings", [])),
            },
        )
    return [{"update": n, **metrics} for n, metrics in sorted(rows.items())]


def record(folder, root=Path("reports")):
    """Read one retrieved GPU run. Return None for unfinished or unrelated jobs."""
    folder, root = _safe(Path(folder)), _safe(Path(root))
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{2,60}", folder.name):
        return None
    reservation = _json(_safe(folder / "reservation.json"))
    receipt = _json(_safe(folder / "receipt.json"))
    if not reservation or not receipt:
        return None
    (job,) = reservation["plan"]["jobs"]
    check = job["check"]
    if check not in RELEASE | PILOTS:
        return None
    ppo = check in (FIRST_PPO, "kinetix-ppo-prefix", "kinetix-jax2d-prefix")
    files, panel = _inventory(folder, root, receipt, ppo=ppo, prefix=check in ("kinetix-ppo-prefix", "kinetix-jax2d-prefix"))
    config = {
        k: job[k]
        for k in ("gpu", "engine", "seed", "task")
        if k in job and re.fullmatch(r"[a-zA-Z0-9_-]+|[sml]/[a-z0-9_]+", str(job[k]))
    }
    config["check"] = check
    if ppo:
        history = []
        source = next(
            (
                folder / n
                for n in ("update.json", "progress.json", "compile.json", "initial.json")
                if folder / n in files
            ),
            None,
        )
        settings = folder / "effective.json"
        score = root / "official/results" / folder.name / "original.json"
        if receipt["status"] == "completed":
            required = {
                "initial.json",
                "compile.json",
                "effective.json",
                "update.json",
                "evaluation.json",
            }
            if not required.issubset(receipt["hashes"]):
                raise ValueError("Missing PPO update or settings")
            meta = _json(folder / "evaluation.json")
            if (
                meta["task"] != job["task"]
                or meta["check"] != check
                or meta["effective_sha256"] != receipt["hashes"]["effective.json"]
                or meta["update_sha256"] != receipt["hashes"]["update.json"]
            ):
                raise ValueError("PPO evaluation does not match receipt")
        if source:
            data = _json(source)
            if (data["level"], data["source"], data["platform"]) != (
                job["task"],
                "original" if check == "kinetix-jax2d-prefix" else "nablaengine",
                "gpu",
            ):
                raise ValueError("Wrong Kinetix GPU experiment")
            cfg, history = ppo_history(
                data,
                _json(settings) if settings in files else {},
                receipt["hashes"],
                _json(score) if score in files else None,
            )
            simulator = score.with_name("simulator.json")
            if simulator in files:
                replay = _json(simulator)
                if (replay["source_run"] != folder.name or replay["backend"] != "nabla_cuda"
                        or replay["training_receipt_sha256"] != hashlib.sha256((folder/"receipt.json").read_bytes()).hexdigest()
                        or replay["effective_sha256"] != receipt["hashes"]["effective.json"]
                        or replay["update_sha256"] != receipt["hashes"]["update.json"]
                        or replay["attempts"] != 20 or replay["evaluation_seed"] != 1):
                    raise ValueError("Unmatched simulator replay")
                by_update = {r["update"]: r for r in history}
                for point, observed in zip(data["checkpoints"], replay["checkpoints"], strict=True):
                    if (point["update"] != observed["update"] or point["decisions"] != observed["decisions"]
                            or point["params_sha256"] != observed["sha256"]):
                        raise ValueError("Unmatched simulator policy")
                    by_update[point["update"]].update({
                        "simulator/"+key: value for key, value in _numbers(observed).items()
                        if key != "decisions"})
            config.update(cfg)
    else:
        history = _timeline(set(files), folder, receipt["hashes"], root, panel, config)
    summary = {
        **_numbers(receipt),
        "status": receipt["status"],
        "failed": receipt["status"] != "completed",
        "score_only": check == "control-score",
        "file_count": len(files),
        "bytes": sum(p.stat().st_size for p in files),
        "full_checkpoints": sum(p.name.startswith("state-" if ppo else "full_") for p in files),
        "actors": sum(p.name.startswith("model-" if ppo else "actor_") for p in files),
    }
    if history:
        summary.update({"final/" + k: v for k, v in history[-1].items()})
    for metric in (
        "nominal/return",
        "native/return",
        "native/score",
        "native/fresh_successes",
        "native/successes",
    ):
        observed = [row for row in history if metric in row]
        if observed:
            best = max(observed, key=lambda row: row[metric])
            summary["best/" + metric] = best[metric]
            summary["best/" + metric + "_update"] = best["update"]
    return {
        "id": folder.name,
        "group": "release" if check in RELEASE else "exploratory",
        "job_type": check,
        "config": config,
        "summary": summary,
        "history": history,
        "files": files,
    }


def records(root=Path("reports")):
    """Yield one historical record for each training/score receipt, including failures."""
    for folder in sorted(_safe(Path(root) / "modal").iterdir()):
        if folder.is_dir() and (item := record(folder, root)) is not None:
            yield item


if __name__ == "__main__":
    totals = defaultdict(int)
    for rec in records():
        for key in ("file_count", "bytes", "full_checkpoints", "actors", "failed"):
            totals[key] += rec["summary"][key]
        totals[rec["group"]] += 1
        totals["history_rows"] += len(rec["history"])
    print(json.dumps(totals, sort_keys=True))
