"""Offline, action-based replay of a local inspector's decision tree.

The verifier regenerates all evidence from reset. It never runs a policy,
loads array data, extracts files or accepts a simulator state from the archive.
"""

import argparse
import json
import zlib
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np

from . import runtime
from .files import read, sha

MAX_BYTES = 8 << 20
MAX_EXPANDED = 32 << 20
MAX_STEPS = 2048
MAX_BRANCHES = 128
SCHEMA = "playgrad.viewer.branches.v1"
PAYLOAD = {"index.jsonl", "samples.npy", "snapshots.json", "policy-memory.json"}
MEMBERS = PAYLOAD | {"manifest.json", "manifest.sha256"}
COLUMNS = ["branch", "decision", "timestamp_s", "duration_ms", "reward", "score"]


def _json(obj):
    return json.dumps(
        obj, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()


def digest(blob):
    return sha256(blob).hexdigest()


def state_hash(state):
    return digest(_json(state))


def _browser_number(token):
    # JSON.stringify sends integral floats (including -0) to the next step as integers.
    x = float(token)
    return int(x) if x.is_integer() and abs(x) < 1e21 else x


def _state(data):
    return json.loads(data, parse_float=_browser_number)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _integer(value, end):
    return type(value) is int and 0 <= value < end


def _actor(task, key):
    """Resolve only inspector choices in this checkout, never an uploaded path."""
    from . import viewer

    _check(
        isinstance(key, str) and key in viewer.policies(task),
        "Unknown inspector policy",
    )
    if key == "rgb":
        return viewer.ACTOR
    if key == "local-ppo":
        return Path("reports/level-epochs") / task / "ckpt/actor_000008.npz"
    if key.startswith("player-"):
        return Path(f"reports/player-epoch/ckpt/actor_{int(key[-1]):06d}.npz")
    if key.startswith("transfer-"):
        return Path("reports/official/portable") / key / "actor.npz"
    if task.startswith("kinetix/"):
        from .agent import family_choices, thrust_choices

        choices = thrust_choices() if task == runtime.THRUST else family_choices()[task]
        _, folder, step = choices[key]
    else:
        folder = Path("reports/pilot") / viewer.PILOTS[task]
        if task == runtime.CRAFT:
            return folder / "policy.npz"
        step = (
            read(folder / "config.json")["values"]["run.updates"]
            if task == runtime.AIM2D
            else 128
        )
    return folder / f"ckpt/actor_{step:06d}.npz"


def actor_hash(task, key):
    return sha(_actor(task, key))


def _revision(task, backend):
    base = Path(__file__).parent
    paths = ["runtime.py", "viewer.html"]
    model = {}
    dt = None
    if task.startswith("kinetix/"):
        paths += ["physics.py", "levels.py", "kinetix_pixels.py"]
        if backend == runtime.PLANAR:
            paths += ["planar.py", "planar_kernels.py"]
        sim = (
            runtime.planar_level(task)
            if backend == runtime.PLANAR
            else runtime.level(task)
        )
        model = {"scene": digest(_json(sim.scene)), "mjcf": digest(sim.xml.encode())}
        dt = sim.params["dt"] * sim.fixed["frame_skip"]
    else:
        paths += ["player_clock.py"]
        if task in runtime.PLAYER_GAMES:
            package = runtime.PLAYER_GAMES[task].__name__.split(".")[-1]
            paths += sorted(
                str(p.relative_to(base))
                for p in (base / package).iterdir()
                if p.suffix in {".py", ".js", ".json"}
            )
        else:
            paths += [
                {
                    runtime.AIM: "aim.py",
                    runtime.AIM2D: "aim2d.py",
                    runtime.CRAFT: "craft.py",
                }[task]
            ]
    return {
        "code": {p: sha(base / p) for p in paths},
        "model": model,
        "inventory": sha("locks/inventory.json"),
    }, dt


def _render(session, *, browser=False):
    """Replay the suffix owned by each branch exactly once, preserving the parent."""
    task, seed = session["task"], session["seed"]
    selected, index = session["branch"], session["index"]
    policy = session["policy"]
    branches = session["branches"]
    _check(
        isinstance(branches, list)
        and 1 <= len(branches) <= MAX_BRANCHES
        and _integer(selected, len(branches)),
        "Invalid branch selection or count",
    )
    _check(task in runtime.TASKS or task in runtime.LEVELS, "Unknown local task")
    camera = session["camera"]
    _check(
        type(camera) is int
        and camera in ((0, 1, 4) if task.startswith("kinetix/") else (0,)),
        "Invalid camera",
    )
    backend = session["backend"] or runtime.TASKS.get(task, "mujoco_cpu")
    _check(sum(len(b["steps"]) for b in branches) <= MAX_STEPS, "Too many decisions")
    root = _json(runtime.reset(task, seed, backend=backend))
    root_sha = digest(root)
    _check(root_sha == session["root"], "Initial state mismatch")
    revision, dt = _revision(task, backend)
    actors = {}

    def identify(key):
        if key is not None and key not in actors:
            actors[key] = actor_hash(task, key)
        return actors.get(key)

    identify(policy)
    header = {
        "task": task,
        "seed": seed,
        "backend": backend,
        "split": "interactive",
        "camera": camera,
        "suite": task.split("/")[0],
    }
    manifest = dict(
        header,
        schema=SCHEMA,
        mode="recorded-actions",
        branch=selected,
        index=index,
        policy=policy,
        root=root_sha,
        revision=revision,
        actors=actors,
        columns=COLUMNS,
        branches=[],
    )
    lines, numeric, histories, restored = [], [], [], []
    snapshots, memory = {}, {}
    expanded = len(root)
    for i, b in enumerate(branches):
        parent, at, name = b["parent"], b["at"], b["name"]
        _check(
            isinstance(name, str)
            and 1 <= len(name) <= 96
            and isinstance(b["steps"], list),
            "Invalid branch label or steps",
        )
        if i:
            _check(
                _integer(parent, i) and _integer(at, len(histories[parent])),
                "Invalid parent or pre-decision fork",
            )
            path = histories[parent][: at + 1]
        else:
            _check(parent is None and _integer(at, 1), "Invalid root branch")
            path = [(root_sha, root)]
        histories.append(path)
        fork, raw = path[-1]
        snapshots[fork] = json.loads(raw)
        meta = {"name": name, "parent": parent, "at": at}
        steps = []
        if browser:
            restored.append(dict(meta, steps=steps))
        for j, row in enumerate(b["steps"], start=at + 1):
            prev, raw = path[-1]
            before = _state(raw)
            _check(
                not (before["terminated"] or before["truncated"]),
                "Action after terminal frame",
            )
            source, key, action = row["source"], row.get("policy"), row["action"]
            _check(
                (source == "manual" and key is None)
                or (source in ("agent", "recorded") and key is not None),
                "Invalid decision source",
            )
            actor = identify(key)
            if key is not None:
                _check(row.get("policy_sha256") == actor, "Actor digest changed")
            tape = None
            if source == "recorded":
                from .viewer_transfer import recording

                ref = recording(task, key)
                _check(
                    j <= len(ref["commands"]) and ref["commands"][j - 1] == action,
                    "Changed original command",
                )
                tape = ref["final"]["trajectory"]
            if key == "rgb":
                # Inspector actors are stateless except for reconstructible visual history.
                context = path if len(path) <= 7 else [path[0], *path[-6:]]
                memory[f"{i}/{j}"] = (
                    {"frames": [h for h, _ in context]}
                    if dt
                    else {"frames": [prev], "pointer_prefix": j - 1}
                )
            _check(len(_json(action)) <= 8192, "Action too large")
            after = runtime.step(task, before, action)
            raw = _json(after)
            expanded += len(raw)
            _check(expanded <= MAX_EXPANDED, "Session exceeds replay memory limit")
            current = digest(raw)
            _check(
                current == row["sha256"], f"State mismatch at branch {i}, decision {j}"
            )
            path.append((current, raw))
            timestamp = after["step"] * dt if dt else after["ticks"] / 60
            duration = (
                1000 * dt
                if dt
                else action.get("duration_ms", 200)
                if isinstance(action, dict)
                else 200
            )
            sample = [i, j, timestamp, duration, after["reward"], after["score"]]
            numeric.append(sample)
            events = {
                k: after[k]
                for k in (
                    "terminated",
                    "truncated",
                    "event",
                    "reason",
                    "hits",
                    "shots",
                    "invalid",
                    "completed",
                )
                if k in after
            }
            decision = {"action": action, "source": source, "sha256": current}
            if key is not None:
                decision["policy"] = key
            lines.append(
                _json(
                    dict(
                        header,
                        **decision,
                        **dict(zip(COLUMNS, sample, strict=True)),
                        parent_sha256=prev,
                        fork_sha256=fork,
                        at=at,
                        policy_sha256=actor,
                        trajectory_sha256=tape,
                        events=events,
                        render_state=current,
                        training_terms=None,
                        derivative_method=None,
                    )
                )
                + b"\n"
            )
            if browser:
                steps.append(dict(decision, state=after, policy_sha256=actor))
        manifest["branches"].append(
            dict(meta, fork_sha256=fork, count=len(b["steps"]), tip_sha256=path[-1][0])
        )
    _check(_integer(index, len(histories[selected])), "Invalid timeline position")
    table = BytesIO()
    np.save(
        table,
        np.asarray(numeric, dtype="<f8").reshape(-1, len(COLUMNS)),
        allow_pickle=False,
    )
    parts = {
        "samples.npy": table.getvalue(),
        "index.jsonl": b"".join(lines),
        "snapshots.json": _json(snapshots),
        "policy-memory.json": _json(memory),
    }
    manifest["sha256"] = {name: digest(blob) for name, blob in parts.items()}
    parts["manifest.json"] = _json(manifest)
    parts["manifest.sha256"] = digest(parts["manifest.json"]).encode()
    summary = {
        "verified": True,
        "task": task,
        "seed": seed,
        "backend": backend,
        "branches": len(branches),
        "decisions": len(lines),
        "snapshots": len(snapshots),
        "selected_sha256": histories[selected][index][0],
        "manifest_sha256": parts["manifest.sha256"].decode(),
    }
    data = {
        "root": json.loads(root),
        "root_sha256": root_sha,
        "branches": restored,
        "seed": seed,
        "policy": policy,
        "camera": camera,
        "branch": selected,
        "index": index,
    }
    return parts, summary, data


def pack(session):
    parts, summary, _ = _render(session)
    _check(sum(map(len, parts.values())) <= MAX_EXPANDED, "Archive too large")
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, blob in sorted(parts.items()):
            archive.writestr(
                ZipInfo(name), blob, compress_type=ZIP_DEFLATED, compresslevel=6
            )
    _check(stream.tell() <= MAX_BYTES, "Archive too large")
    return stream.getvalue(), summary


def _read(blob):
    _check(len(blob) <= MAX_BYTES, "Archive too large")
    try:
        with ZipFile(BytesIO(blob)) as archive:
            _check(
                len(archive.infolist()) == len(MEMBERS)
                and set(archive.namelist()) == MEMBERS,
                "Invalid archive members",
            )
            _check(
                all(
                    e.compress_type == ZIP_DEFLATED and not e.flag_bits & 1
                    for e in archive.infolist()
                )
                and sum(e.file_size for e in archive.infolist()) <= MAX_EXPANDED,
                "Invalid compression or size",
            )
            parts = {k: archive.read(k) for k in MEMBERS}
    except (BadZipFile, zlib.error, EOFError, NotImplementedError) as exc:
        raise ValueError("Unreadable branch archive") from exc
    _check(
        parts["manifest.sha256"] == digest(parts["manifest.json"]).encode(),
        "Manifest checksum mismatch",
    )
    header = json.loads(parts["manifest.json"])
    _check(header["schema"] == SCHEMA, "Unknown branch schema")
    _check(
        header["sha256"] == {k: digest(parts[k]) for k in PAYLOAD},
        "Payload checksum mismatch",
    )
    branches = header["branches"]
    _check(1 <= len(branches) <= MAX_BRANCHES, "Invalid branch count")
    for b in branches:
        b["steps"] = []
    for i, line in enumerate(BytesIO(parts["index.jsonl"])):
        _check(i < MAX_STEPS, "Too many decisions")
        row = json.loads(line)
        _check(_integer(row["branch"], len(branches)), "Invalid branch number")
        branches[row["branch"]]["steps"].append(row)
    return header, parts


def unpack(blob, *, task=None, backend=None):
    header, original = _read(blob)
    if task is not None:
        _check(
            header["task"] == task
            and header["backend"] == (backend or runtime.TASKS.get(task, "mujoco_cpu")),
            f"Open {header['task']} with {header['backend']} before loading this archive",
        )
    parts, summary, data = _render(header, browser=task is not None)
    _check(
        original == parts,
        "Regenerated evidence differs from archive. Check runtime, actors, snapshots and samples.",
    )
    return dict(summary, archive_sha256=digest(blob)), data


def verify(trace: Path, out: Path):
    _check(trace.stat().st_size <= MAX_BYTES, "Archive too large")
    summary, _ = unpack(trace.read_bytes())
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x") as report:
        json.dump(summary, report, sort_keys=True, indent=2)
        report.write("\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.trace, args.out)))
