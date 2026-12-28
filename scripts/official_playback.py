"""Re-render recorded independent trajectories without running simulation."""

from __future__ import annotations

import base64
import io
import math

import numpy as np
from PIL import Image

from playgrad.files import read, sha
from playgrad.kinetix_pixels import Camera
from playgrad.physics import load

LANES = ("original", "full_closed", "planar_closed")


def choose(checks):
    """Choose illustrative states only. The transfer chart retains every score."""
    selected = {}

    def include(row, label):
        if row:
            selected.setdefault(row["update"], []).append(label)

    include(checks[0], "Initial" if checks[0]["update"] == 0 else "First saved")
    include(
        next((r for r in checks if r["original"]["outcome"] == "goal"), None),
        "First goal",
    )
    include(max(checks, key=lambda x: x["original"]["score"]), "Best original return")
    different = [
        r for r in checks if r["original"]["outcome"] != r["full_closed"]["outcome"]
    ]
    include(
        next(
            (r for r in different if r["update"] == 4880), next(iter(different), None)
        ),
        "Outcomes differ",
    )
    include(checks[-1], "Last saved")
    return selected


def sprite(camera, q, v):
    # One image per lane per checkpoint. Frames are selected by integer crop,
    # without interpolation between physical states.
    cols = math.ceil(math.sqrt(len(q)))
    w, h = camera.size
    picture = Image.new("RGB", (w * cols, h * math.ceil(len(q) / cols)), "white")
    for i, (pose, speed) in enumerate(zip(q, v, strict=True)):
        frame = camera.rgb({"q": pose, "v": speed, "step": i})
        picture.paste(Image.fromarray(frame), ((i % cols) * w, (i // cols) * h))
    buffer = io.BytesIO()
    picture.save(buffer, format="PNG", compress_level=4)
    return cols, base64.b64encode(buffer.getvalue()).decode("ascii")


def lane(camera, tape, key, summary, active):
    n = summary["steps"]
    poses = tape[key + "_q"]
    speed = tape[key + "_v"]
    rewards = tape[key + "_rewards"]
    actions = tape[key + "_actions"]
    if not (
        0 < n <= 256
        and poses.shape == speed.shape == (n + 1, 3 * len(camera.slots))
        and actions.shape == (n, 6)
        and rewards.shape == (n,)
        and all(np.isfinite(v).all() for v in (poses, speed, rewards, actions))
    ):
        raise ValueError(f"Bad {key} trace dimensions or nonfinite state")
    if summary["outcome"] not in {"goal", "hazard", "timeout"}:
        raise ValueError("Expected a complete closed-loop trajectory")
    score = np.concatenate(([0.0], np.cumsum(rewards, dtype=np.float64)))
    np.testing.assert_allclose(score[-1], summary["score"], rtol=0, atol=5e-6)
    score[-1] = summary["score"]
    applied = np.clip(
        actions[:, active], np.where(np.array(active) < 4, -1.0, 0.0), 1.0
    )
    cols, png = sprite(camera, poses, speed)
    return {
        "end": summary["outcome"],
        "n": n,
        "score": score.round(7).tolist(),
        "a": applied.round(5).tolist(),
        "cols": cols,
        "png": png,
    }


def paired_device_lanes(src, info, camera, samples):
    """Append only independently replayed, hash-matched snapshots of the original actor."""
    if info["job"] != "transfer-h4-001":
        return []
    run = src.parent / "modal/h4-boundary-001"
    if not (run / "receipt.json").is_file():
        return []
    receipt = read(run / "receipt.json")
    if receipt["status"] != "completed" or receipt["protocol_violation"]:
        raise ValueError("Invalid GPU replay")
    selected = {s["update"]:s for s in samples}
    totals = []
    for variant in ("baseline", "free"):
        result = run/variant/"result.json"
        if sha(result) != receipt["hashes"][variant+"/result.json"]:
            raise ValueError("GPU replay result changed")
        data = read(result)
        if data["solver_warnings"]:
            raise ValueError("Unexpected GPU replay diagnostics")
        count = 0
        for native, device in zip(info["checks"], data["checks"], strict=True):
            u = device["update"]
            file = run/variant/f"{u:06d}.npz"
            if (any(native[k] != device[k] for k in ("update","actor","trace_sha256","original"))
                or not sha(file) == device["replay_sha256"] == receipt["hashes"][str(file.relative_to(run))]):
                raise ValueError("Mismatched paired GPU replay")
            count += native["original"]["outcome"] != device["closed"]["outcome"]
            if u in selected:
                with np.load(file, allow_pickle=False) as tape:
                    track = lane(camera, tape, "closed", device["closed"], info["active"])
                selected[u].setdefault("gpu", []).append(track)
        totals.append(count)
    return totals


def family_playback(src, directory):
    """Render authenticated independent Jax2D and device activity at fixed milestones."""
    job = directory.name
    contacts = src / "families/contacts"
    manifest = contacts / f"{job}.json"
    panel = directory / "transfer-gap.json"
    if not (manifest.is_file() and panel.is_file()):
        return None
    info = read(manifest)
    if not info["rows"] or not all("motion_sha256" in r for r in info["rows"]):
        return None
    from playgrad.families import inputs
    from playgrad.levels import Level
    from scripts.family_feedback import select

    device = src.parent / "modal" / job
    receipt = read(device / "receipt.json")
    from scripts.family_archive import sources
    feedback_root, feedback_receipt = sources(device)
    partial = device != feedback_root

    def verified(name, expected=None):
        base, evidence = (feedback_root, feedback_receipt) if name.startswith("feedback/") else (device, receipt)
        path = base / name
        digest = sha(path)
        if digest != evidence["hashes"][name] or (expected is not None and expected != digest):
            raise ValueError(f"Device archive changed at {name}")
        return path

    gpu = read(verified("feedback/result.json", info["feedback"]))
    nominal = read(verified("bench/eval_bench_nominal.json"))
    original = directory / "native-curve.json"
    curve = read(original)
    gap = read(panel)
    task = curve["level"]
    if not (
        info["job"] == job and task == info["task"] == gpu["task"] == gap["task"]
        and info["original"] == sha(original) and gpu["policy"] == curve["policy"]
    ):
        raise ValueError("Different simulator or task provenance")
    updates = [r["update"] for r in curve["rows"]]
    chosen = select(nominal, updates, partial=partial)
    if not (updates == sorted(set(updates)) and chosen == gap["selection"] == gpu["selection"]):
        raise ValueError("Family selection differs from nominal ranking")
    reasons = {0: ["Initial"], chosen["peak"]: ["Nominal peak"]}
    reasons.setdefault(updates[-1], []).append("Last saved · partial" if partial else "Last saved")
    camera = Camera(load(task), downscale=2)
    if camera.slots != info["moving_body_ids"]:
        raise ValueError("Body order changed")
    active = inputs(Level(task))[0]
    samples = []
    disagreements = 0
    for host, engine, audit, row in zip(
        curve["rows"], gpu["rows"], info["rows"], gap["curve"], strict=True
    ):
        u = host["update"]
        if not (
            u == engine["update"] == audit["update"] == row["update"]
            and host["actor"] == engine["actor"] == audit["actor"] == row["actor"]
            and row["nominal"] == (nominal["results"][str(u)]["return"] if u else None)
        ):
            raise ValueError("Actor or nominal value differs across records")
        for key, source, file in (("original", host, "trajectory"), ("engine", engine, "trace")):
            expected = {k: source[k] for k in (file, "event", "steps", "score")}
            if not (
                expected == audit[key] and row[key] == expected["event"]
                and row[key + "_steps"] == expected["steps"]
                and row[key + "_score"] == expected["score"]
            ):
                raise ValueError("Inconsistent frozen score")
        disagreements += host["event"] != engine["event"]
        if u not in reasons:
            continue
        for name in ("peak", "last_saved" if partial else "final"):
            if u == chosen[name] and gap[name] != row:
                raise ValueError("Milestone summary changed")
        verified(f"bench/ckpt/actor_{u:06d}.npz", host["actor"])
        feedback = verified(f"feedback/{u:06d}.npz", engine["trace"])
        path = directory / f"{u:06d}/native.npz"
        motion = contacts / job / f"{u:06d}.npz"
        if sha(path) != host["trajectory"] or sha(motion) != audit["motion_sha256"]:
            raise ValueError(f"Original archive changed at {u}")
        lanes = []
        with (np.load(path, allow_pickle=False) as native,
              np.load(motion, allow_pickle=False) as poses,
              np.load(feedback, allow_pickle=False) as replay):
            for name in ("q", "v"):
                np.testing.assert_array_equal(poses[name][0], replay[name][0])
            for summary, states, commands in ((host, poses, native), (engine, replay, replay)):
                tape = {"data_q": states["q"], "data_v": states["v"],
                        "data_rewards": commands["rewards"], "data_actions": commands["actions"]}
                track = lane(camera, tape, "data", dict(summary, outcome=summary["event"]), active)
                if states["contacts"].shape != (track["n"],):
                    raise ValueError("Incomplete contact series")
                track["contact"] = [False, *(states["contacts"] > 0).tolist()]
                lanes.append(track)
        samples.append({"update": u, "labels": reasons[u], "lanes": lanes, "nominal": row["nominal"]})
    return {
        "family": True, "peak": chosen["peak"], "samples": samples, "active": active,
        "dt": camera.dt, "size": camera.size, "disagreements": [disagreements], "total": len(updates),
    }


def playback(src, directory):
    folder = src / "drift" / directory.name
    if not (folder / "drift.json").exists():
        return family_playback(src, directory)
    info = read(folder / "drift.json")
    curve = read(directory / "native-curve.json")
    if info["job"] != directory.name or info["task"] != curve["level"]:
        raise ValueError("Drift job and original replay are from different tasks")
    camera = Camera(load(curve["level"]), downscale=2)
    if camera.slots != info["moving_ids"]:
        raise ValueError("Camera and replay body order differ")
    checks = sorted(info["checks"], key=lambda x: x["update"])
    refs = {row["update"]: row for row in curve["rows"]}
    if [r["update"] for r in checks] != sorted(refs):
        raise ValueError("Incomplete drift panel")
    reasons = choose(checks)
    samples = []
    for record in checks:
        update = record["update"]
        ref = refs[update]
        if (
            not record["fresh_reference_exact"]
            or record["actor"] != ref["actor"]
            or record["original_sha256"] != ref["trajectory"]
            or record["original"]
            != {"score": ref["score"], "steps": ref["steps"], "outcome": ref["event"]}
        ):
            raise ValueError("Original replay differs from drift reference")
        if update not in reasons:
            continue
        path = folder / f"{update:06d}.npz"
        if sha(path) != record["trace_sha256"]:
            raise ValueError(f"Pose trace changed at {update}")
        with np.load(path, allow_pickle=False) as tape:
            lanes = [lane(camera, tape, k, record[k], info["active"]) for k in LANES]
        samples.append({"update": update, "labels": reasons[update], "lanes": lanes})
    return {
        "gpu_diff": paired_device_lanes(src, info, camera, samples),
        "samples": samples,
        "active": info["active"],
        "dt": camera.dt,
        "size": camera.size,
        "disagreements": [
            sum(r[k]["outcome"] != r["original"]["outcome"] for r in checks)
            for k in LANES[1:]
        ],
        "total": len(checks),
    }
