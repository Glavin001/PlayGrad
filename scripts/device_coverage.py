"""Reconcile per-level CUDA execution, independent trajectory errors and same-state scoring."""
from collections import Counter
from pathlib import Path
import math

import numpy as np
from PIL import Image

from playgrad.files import read, sha, write
from playgrad.device_trace import verify


def require(ok, label):
    if not ok:
        raise ValueError(label)


def classify(row):
    # Match the pre-existing step-size selection in families_gpu.sensitivity.
    fd = row["fd"]
    switch = row["event_change"]
    require(len(fd) == len(switch) >= 2 and all(map(math.isfinite,
            [*fd, *row["gradient"], row["adjoint"], row["disconnected_max"]])), "Malformed derivative")
    ref = next((x for i, (x, y) in enumerate(zip(fd, fd[1:]))
                if not (switch[i] or switch[i+1]) and abs(x-y) <= .001 + .05 * abs(x)), None)
    agrees = ref is not None and abs(row["adjoint"] - ref) <= .001 + .05 * abs(ref)
    require(ref == row["reference"] and agrees == row["agrees"]
            and row["gradient"][row["binding"]] == row["adjoint"], "Derivative evidence changed")
    if ref is None:
        return "event switch" if any(switch) else "unstable FD"
    if not agrees:
        return "disagreement"
    if row["disconnected_max"] >= 1.e-6:
        return "unused input"
    return "consistent"


def inspect_probe(path, data, catalog):
    require(data["permutation"] and data["diagnostics"]["bwd_calls"] > 0 and
            data["diagnostics"]["fwd_calls"] > 0, "Missing replay or derivative")
    camera = data["camera"]
    strip = path/"mixed.png"
    require(sha(strip) == camera["sha256"] and camera["frames"] == 1 + len(data["motion"]["mixed"]["trace"]),
            "RGB receipt mismatch")
    with Image.open(strip) as img:
        arr = np.asarray(img.convert("RGB"))
        require(img.width % camera["frames"] == 0 and np.any(arr != arr[0,0]), "Empty RGB evidence")
        w = img.width // camera["frames"]
        require(np.any(arr[:,:w] != arr[:,-w:]) == camera["changed"], "Incorrect RGB change flag")
    probes = data["sensitivities"]
    require(sorted(r["binding"] for r in probes) == sorted(catalog["active"]), "Missing input probe")
    verdicts = {str(r["binding"]):classify(r) for r in probes}
    motion = {}
    require(set(data["motion"]) == {"idle", "mixed"}, "Missing control replay")
    for engine in ("mujoco", "jax2d"):
        runs = [v["comparisons"][engine] for v in data["motion"].values()]
        motion[engine] = dict(worst_p95=max(x for m in runs for x in m["p95"].values()),
                              event_match=all(m["length_match"] and not m["event_mismatches"] for m in runs))
    return dict(run=path.parents[2].name, controls=verdicts, motion=motion,
                camera_sha256=camera["sha256"], warnings=data["solver_warnings"], frames=camera["frames"], changed=camera["changed"],
                sensitivity_check=data["sensitivity_checks"])


def inspect_score(root, run, name, data):
    folder = root/"gpu-scoring"
    if run != "families-tape-001":
        folder /= run
    if not (folder/"observations.json").exists() and run != "families-tape-001":
        return None
    score = read(folder/"score.json")
    require(score["run"] == run, "Score identity")
    meta = score["levels"][name]
    if run == "families-tape-001":
        fields = read(root/"symbolic.json")["device_tape"][name]
    else:
        report = read(folder/"observations.json")
        require(report["score_sha256"] == sha(folder/"score.json"), "Observation provenance")
        fields = report["levels"][name]
    tape = root/"modal"/run/"levels"/name/"decisions.npz"
    original = folder/(name+".npz")
    require(sha(tape) == meta["source_sha256"] and sha(original) == meta["replay_sha256"], "Replay hashes")
    with np.load(tape, allow_pickle=False) as src, np.load(original, allow_pickle=False) as dst:
        require(str(src["name"]) == name and str(src["backend"]) == "nabla_cuda", "Wrong tape")
        params = read(Path("upstream/Kinetix/kinetix/levels")/(name+".json"))["env_params"]
        truth = verify(src, dst, max_timesteps=params["max_timesteps"])
        require(all(meta[k] == v for k,v in truth.items()), "Score mismatch")
        for stream in range(4):
            selected = src["stream"] == stream
            events = src["expected_event"][selected]
            require(len(events) and not events[:-1].any()
                    and np.array_equal(src["step"][selected], np.arange(len(events))), "Broken replay stream")
    errors = fields["max_absolute_errors"]
    require(len(errors) == 22 and max(errors.values()) <= 1.e-5
            and fields["decisions"] == meta["decisions"] == data["native_replay"]["decisions"],
            "Missing native field or decision")
    return dict(run=run, entity_error=max(errors.values()),
                **{k:meta[k] for k in ("decisions","wins","hazards","reward_max_abs")})


def collect(root=Path("reports")):
    catalog = read(root/"families.json")["levels"]
    built = read(root/"compiled-models.json")["levels"]
    names = sorted(read("locks/inventory.json")["kinetix"])
    require(set(names) == set(catalog) == set(built), "Incomplete local model set")
    rows = {name:{} for name in names}
    for receipt in sorted((root/"modal").glob("*/receipt.json")):
        folder = receipt.parent
        plan = read(folder/"reservation.json")["plan"]
        job, = plan["jobs"]
        if job["check"] not in ("family-probe", "family-tape"):
            continue
        result = read(receipt)
        if result["status"] != "completed":
            continue
        require(not result["protocol_violation"] and result["seconds"] <= 600, "Unsafe job")
        cache = read(folder/"cache.json")
        for name in job["levels"]:
            path = folder/"levels"/name
            record = read(path/"family.json")
            build = built[name]
            key = build["key"]
            require(record["completed"] and record["actual_backend"] == "nabla_cuda" and
                    record["level"] == name and record["manifest_sha256"] == catalog[name]["manifest_sha256"]
                    == build["manifest_sha256"] == plan["files"][f"runs/families/{name}/manifest.json"]
                    and record["build"]["key"] == key and not record["build"]["built"]
                    and cache[f"libdk_g1_sm_89_{key}.so"] == build["sha256"], name)
            files = ["family.json"]
            if job["check"] == "family-probe":
                files.append("mixed.png")
            if "native_replay" in record:
                files.append("decisions.npz")
            for f in files:
                require(result["hashes"].get(f"levels/{name}/{f}") == sha(path/f), "Receipt mismatch")
            if job["check"] == "family-probe":
                rows[name].update(inspect_probe(path, record, catalog[name]))
            if "native_replay" in record:
                rows[name]["scoring"] = inspect_score(root, folder.name, name, record)
    return rows


def totals(rows):
    probes = [r for r in rows.values() if r.get("run")]
    scores = [r["scoring"] for r in rows.values() if r.get("scoring")]
    modes = Counter(v for r in probes for v in r["controls"].values())
    return dict(levels=len(rows), executed=len(probes), rgb_frames=sum(r["frames"] for r in probes),
                changed=sum(r["changed"] for r in probes), warnings=sum(bool(r["warnings"]) for r in probes),
                sensitivity=sum(r["sensitivity_check"] for r in probes), controls=sum(modes.values()),
                verdicts=dict(modes), scored=len(scores), decisions=sum(r["decisions"] for r in scores),
                goals=sum(r["wins"] for r in scores), hazards=sum(r["hazards"] for r in scores),
                entity_error=max((r["entity_error"] for r in scores),default=None),
                reward_error=max((r["reward_max_abs"] for r in scores),default=None))


def report(root=Path("reports")):
    rows = collect(root)
    t = totals(rows)
    write(root/"device"/"summary.json",dict(totals=t, levels=rows))
    lines = [
        "# Kinetix on NVIDIA", "",
        f"**{t['executed']} of {len(rows)} levels ran on the L4.** Each executed level used a verified "
        "local build of NablaEngine 1.1.0, replayed idle and mixed controls in both batch orders, "
        "rendered a nonempty strip and recorded forward and reverse calls. "
        f"The RGB strips contain {t['rgb_frames']} frames. First and last frames differed on {t['changed']} levels. "
        f"Solver warnings occurred on {t['warnings']} levels. These checks use the candidate simulator. "
        "The [training runs](../official/README.md) use 1.0.5.", "",
        f"**{t['sensitivity']} levels passed the short derivative check.** Of {t['controls']} active input bindings, "
        f"{t['verdicts'].get('consistent',0)} agreed with a stable centered difference. The [probe](../../scripts/families_gpu.py) "
        "tests one velocity coordinate per control. It selects the first neighboring pair of scales with unchanged "
        "role events and slopes within 0.001 plus 5% of the first slope. The adjoint must match within that same tolerance. "
        "A level also requires a nonzero response above 0.01, inactive channels below 1e−6 and no solver warnings. "
        "A switch of contact geometry may occur without changing the role event. See the [separate multi-step checks](../windows/device.md) for longer gradients and solver warnings.",
        "", "## Independent scoring and physics", "",
        f"The [original Kinetix environment](../../reference/kinetix_tape.py) replayed {t['decisions']:,} recorded decisions "
        f"on {t['scored']} levels, with {t['goals']} goals and {t['hazards']} hazards. It received the GPU poses and "
        "pair masks. The replay verifies actions, scoring, hard events and the clock. In each row we also compare "
        f"eleven entity fields before and after the decision. Maximum reward error was {t['reward_error']} "
        f"and maximum feature error was {t['entity_error']}. Streams stop at first terminal or the 96-decision probe cap. "
        "These are scripted checks, not policy win rates.", "",
        "The two motion columns use independent trajectories. Each shows the worst normalized p95 across four fields "
        "and both short command sequences, expressed as a percentage. An asterisk marks a difference in terminal event "
        "or trace length. GPU execution and same-state score matches alone cannot establish independent motion fidelity.", "",
        "| Level and GPU record | RGB | Active inputs | Short check | MuJoCo | Jax2D | Scored decisions |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for name,r in rows.items():
        if not r.get("run"):
            lines.append(f"| {name} | — | — | Missing | — | — | — |")
            continue
        url = f"../modal/{r['run']}/levels/{name}"
        reasons = [f"{key} {v}" for key,v in r["controls"].items() if v != "consistent"]
        if r["warnings"]:
            reasons.append("solver warning")
        status = "Pass" if r["sensitivity_check"] else (", ".join(reasons) or "weak response")
        score = r.get("scoring")
        n = f"[{score['decisions']}](../modal/{score['run']}/levels/{name}/decisions.npz)" if score else "—"
        motion = [f"{100*r['motion'][key]['worst_p95']:.3f}%" + ("" if r["motion"][key]["event_match"] else "*")
                  for key in ("mujoco","jax2d")]
        lines.append(f"| [{name}]({url}/family.json) | [{r['frames']}]({url}/mixed.png) | {len(r['controls'])} "
                     f"| {status} | {motion[0]} | {motion[1]} | {n} |")
    lines.extend(["", "## Reproduce locally", "",
        "From the prepared checkout run the following inside the Linux dev container. Replace the example run ID "
        "with any other recorded probe containing substeps. The first four replayed scenes are archived "
        "in [the original scoring report](../gpu-scoring/README.md).",
        "", "```sh", "python -m scripts.score_device_trace reports/modal/kinetix-check-01 runs/check-01 --observations",
        "python -m scripts.device_coverage", "```", "",
        "The second command verifies the archived hash links, input coverage, RGB strips, controls and original score "
        "arrays before rebuilding this table and [machine-readable summary](summary.json)."])
    (root/"device"/"README.md").write_text("\n".join(lines)+"\n")
    print(t)


if __name__ == "__main__":
    report()
