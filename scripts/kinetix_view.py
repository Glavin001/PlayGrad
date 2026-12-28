"""Build a single offline comparison inspector from measured Kinetix reports."""

import base64
import json
from pathlib import Path

import numpy as np

REPORTS = Path(__file__).resolve().parents[1] / "reports"
H4 = "s/h4_thrust_aim"


def load(name):
    return json.loads((REPORTS / (name + ".json")).read_text())


def pilot(runs, name):
    run = runs[name]
    assert run["status"] == "completed"
    results = {}
    for key in ("native", "mujoco_cpu", "nabla_cuda"):
        results[key] = [
            {k: run[key][phase][k] for k in ("successes", "average_score", "trials")}
            for phase in ("initial", "trained")
        ]
    steps = run.get("steps") or run["training"]["transitions"]
    return {"name": name, "steps": steps, "results": results}


def probe(runs, level, meta):
    name = meta["run"]
    path = REPORTS / "modal" / name
    run = runs[name]
    if level == H4:
        image = path / "probe.png"
        metrics = {"contact": run["probe"]["contact"]["decision"]}
    else:
        image = path / "levels" / level / "mixed.png"
        motion = run["levels"][level]["motion"]
        metrics = {
            engine: max(
                max(sample[engine]["p95"].values()) for sample in motion.values()
            )
            for engine in ("jax2d", "mujoco")
        }
    rgb = "data:image/png;base64," + base64.b64encode(image.read_bytes()).decode()
    return dict(name=name, rgb=rgb, gradient=meta["gradient_check"], **metrics)


def recorded_contacts(level):
    base = REPORTS / "kinetix-tape" / level.replace("/", "-")
    with (
        np.load(base.with_suffix(".npz")) as tape,
        np.load(str(base) + "-native.npz") as replay,
    ):
        return [
            {
                "pairs": [np.argwhere(np.triu(step, 1)).tolist() for step in frame],
                "event": int(event),
                "timeout": bool(timeout),
            }
            for frame, event, timeout in zip(
                tape["active_pairs"], replay["event"], replay["truncated"], strict=True
            )
        ]


def build():
    coverage = load("coverage")["tasks"]
    runs = load("phase2")["runs"]
    public = load("kinetix_sfl_original")
    port = load("kinetix_sfl")
    prefix = load("kinetix_sfl_prefix")
    native = load("native-results")
    for key, agent in public["agents"].items():
        other = port["agents"][key]
        assert agent["sha256"] == other["sha256"]
        for level, wins in agent["wins_by_id"].items():
            paired = other["wins_by_id"][level]
            assert paired["original"] == wins["original"]
            wins["port"] = paired["port"]
        for size, score in agent["scores"].items():
            paired = other["scores"][size]
            assert paired["original_wins"] == score["original_wins"]
            for field in ("port", "port_wins", "levels_over_five_points"):
                score[field] = paired[field]
        agent["matching"] = [
            [
                sum(prefix[size][key]["matching_decisions"][idx] for size in "sml"),
                sum(prefix[size][key]["shared_decisions"][idx] for size in "sml"),
            ]
            for idx in (0, 1)
        ]
    short = load("kinetix_matrix")
    long = load("kinetix_matrix_long")
    levels = {}
    tapes = load("kinetix-tape")["levels"]
    for key, item in sorted(coverage.items()):
        if not key.startswith("kinetix/"):
            continue
        level = key.removeprefix("kinetix/")
        row = levels[level] = {k: item[k] for k in ("long", "smooth", "contact")}
        for kind in ("original", "port"):
            mask = long["levels"][level][kind + "_success_mask"]
            assert mask.count("1") == row["long"][kind] and len(mask) == 100
            row[kind] = mask
        if "probe" in item:
            row["probe"] = probe(runs, level, item.get("integration_probe", item["probe"]))
        if "windows" in item:
            windows = item["windows"]["windows"]
            row["warning_count"] = sum(item["windows"]["warnings"].values())
            row["gradients"] = []
            for h in (1, 4, 8, 16):
                velocity, score = (list(windows[f"{metric}_{h}"]["by_binding"].values())
                                   for metric in ("selected_velocity", "native_score"))
                row["gradients"].append(dict(
                    horizon=h, samples=sum(x["samples"] for x in velocity),
                    velocity=sum(x["agreement"] for x in velocity),
                    score=sum(x["agreement"] for x in score),
                    nonzero=sum(x["nonzero"] for x in score),
                    switches=sum(x["switches"] for x in velocity)))
        if level in tapes:
            row["tape"] = recorded_contacts(level)
        names = [item["training"]["run"]] if "training" in item else []
        if level == H4:
            names += ["h4-ppo-001", "h4-shac-001"]
        names.extend(sorted(item.get("native_pilots", {})))
        row["pilots"] = [pilot(runs, name) for name in names]
    traces = {k: v["trace"] for k, v in load("comparisons")["thrust"].items()}
    return {
        "levels": levels,
        "agents": public["agents"],
        "fresh": {
            run["run"]: [run["curve"][i]["fresh"]["successes"] for i in (0, -1)]
            for run in native
        },
        "attempts": public["attempts_per_level"],
        "traces": traces,
        "summary": short["summary"],
        "thresholds": short["thresholds"],
    }


def render():
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(build(), separators=(",", ":"), sort_keys=True).replace(
        "<", r"\u003c"
    )
    return template.replace("/*RESULTS*/", data)


if __name__ == "__main__":
    (REPORTS / "kinetix.html").write_text(render())
