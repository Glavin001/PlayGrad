"""Produce the supplementary native-win audit without rerunning experiments."""

import argparse
from collections import Counter
from pathlib import Path

from playgrad.files import read, sha, write
from scripts.positive_planar import ROOT


def group(r):
    if r["source"] == "live":
        return "live"
    if r["source"] == "archive":
        return "prior"
    return "SFL" if r["index"] < 80 else "periodic"


def report(root):
    ref = read(root / "original.json")["levels"]
    levels = read(root / "planar.json")["levels"]
    live = read(root / "live.json")
    extra = read(root / "live_planar.json")
    if extra["base_sha256"] != sha(root / "planar.json") or extra["live_sha256"] != sha(
        root / "live.json"
    ):
        raise ValueError("Live controls do not match this replay")
    levels[extra["level"]] = extra
    rows = [r for v in levels.values() for r in v["results"]]
    count = Counter(r["outcome"] for r in rows)
    exact = sum(r["same_goal_step"] for r in rows)
    successes = sum(bool(v["shared"]) for v in levels.values())
    aligned = sum(bool(v["same_step"]) for v in levels.values())
    controls = sum(bool(v["results"]) for v in levels.values())
    incomplete = sum(len(v["unfinished"]) for v in ref.values())
    available = len(levels)
    miss = [
        {
            "level": name,
            "source": r["source"],
            "index": r["index"],
            "outcome": r["outcome"],
            "original_steps": r["original_steps"],
            "planar_steps": r["planar_steps"],
        }
        for name, v in levels.items()
        for r in v["results"]
        if not r["same_goal_step"]
    ]
    write(
        root / "summary.json",
        {
            "screened": available,
            "native_positive_levels": controls,
            "shared_levels": successes,
            "same_step_levels": aligned,
            "native_wins": len(rows),
            "planar_outcomes": dict(count),
            "same_step": exact,
            "deviations": miss,
            "missing_native_win": [n for n, v in levels.items() if not v["original_wins"]],
            "missing_shared_win": [n for n, v in levels.items() if not v["shared"]],
            "shared_examples": {
                name: next(r for r in v["results"] if r["outcome"] == "goal")
                for name, v in levels.items()
                if v["shared"]
            },
            "inputs": {path: sha(root / path) for path in ("planar.json", "live_planar.json")},
        },
    )
    text = f"""# Replay of native Kinetix wins in the CPU planar solver

The [locked comparison](../planar/long.json) had **{available} layouts without an original win**. This separate search found native successes on **{controls}**. On **{successes}** layouts at least one schedule reached the goal in both simulations. On **{aligned}** at least one reached it on the same decision.

The scalar PlayGrad run replayed all {len(rows)} winning entries. It recorded {count["goal"]} goals ({exact} at the original step), {count["hazard"]} hazards, {count["timeout"]} timeouts and {count["prefix_end"]} unfinished at the end of the supplied commands. Entries can repeat controls. Selection depends on original outcomes, so these examples cannot estimate success rates or establish parity. The other {available - controls} layouts still lack a positive control in this search.

## Controls and evidence

Each layout uses its named upstream reset. The port checks every moving body's initial pose and velocity against the [native reset fixtures](../kinetix-camera/measurements.json) at float32 precision. The solver is the opt-in CPU MJCF free-motion step with JAX planar constraints. The original uses continuous Kinetix and Jax2D with automatic reset disabled. A win requires upstream `GoalR` or the corresponding port event +1, respectively.

* **Prior** counts wins among 48 [previously scored schedules](../positive-controls/protocol.md). The schedule and its original outcome must pass the archived digest checks.
* **SFL** counts wins in upstream replay of 80 action prefixes recorded **on the port** with two public SFL policies. Slots 0–19 and 20–39 are the 1M and paper policies with [manifold observations](../kinetix_sfl.json). Slots 40–59 and 60–79 use their [contacts-only observations](../kinetix_sfl_contacts_only.json). The SFL model never sees the replay state. This is an open-loop diagnostic. It makes no claim about closed-loop transfer.
* **Periodic** counts wins on slots 80–99, a shared four-phase motor pattern with alternating thrust. Both polarities use half-periods 3, 6, 10, 16, 24, 36, 48, 60, 84 and 120 decisions.
* **Live** reports a separate recovery check. The first screen left just one layout, `{live["level"]}`, with wins in the [public policy evaluation](../kinetix_sfl_original.json) and no winning example. We ran the frozen 1M policy in original Kinetix at the archived key 1, retaining its original 40-level batch and evaluating 20 independent attempts sequentially. It solved {len(live["discrete_wins"])}/20 compared with the archived {live["archived_win_count"]}/20. Replay of those [action prefixes](live_commands.npz) through the original continuous API yielded {extra["original_wins"]} wins. [Original results](live.json) and [paired scalar controls](live_planar.json) include each success index.
* **Shared** counts these original wins that also reached a goal with the scalar planar solver. **Exact** counts shared wins at the original decision. For each layout the example identifies the first shared schedule, with a zero-based archive, probe or live index and one-based original / port goal step.

Both engines receive the same command stream until their first terminal event or the available prefix ends. Of {available * 100:,} initial probe replays, {incomplete} had an incomplete prefix with no terminal event by its last recorded decision. Zeros used to pad the native batch never count as actions in the analysis. The port stops at the last available command. A full episode lasts at most 256 decisions.

[Summary and deviations](summary.json) · [Probe actions](actions.npz) · [Lengths and digests](inputs.json) · [Initial original outcomes](original.json) · [Initial paired replays](planar.json)

| Layout | Prior | SFL | Periodic | Live | Shared | Exact | Example | Steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
"""
    for name, v in levels.items():
        c = Counter(group(r) for r in v["results"])
        hit = next((r for r in v["results"] if r["outcome"] == "goal"), None)
        example = f"{hit['source']} {hit['index']}" if hit else "—"
        steps = f"{hit['original_steps']} / {hit['planar_steps']}" if hit else "—"
        text += f"| {name} | {c['prior']} | {c['SFL']} | {c['periodic']} | {c['live']} | {v['shared']} | {v['same_step']} | {example} | {steps} |\n"
    text += """
## Where the replays diverged

All failed transfers and mismatched goal steps are included here. A prefix end means no terminal event was observed before the recorded controls ran out.

| Layout | Schedule | Original goal | Port outcome | Port step |
| --- | --- | ---: | --- | ---: |
"""
    for r in miss:
        text += f"| {r['level']} | {r['source']} {r['index']} | {r['original_steps']} | {r['outcome']} | {r['planar_steps']} |\n"
    text += """
## Reproduce locally

Run from the repository root in the prepared Linux Docker development image. To step a single winning example using only PlayGrad and the committed actions, choose a layout from the table.

```python
from playgrad.files import read
from playgrad.planar import PlanarLevel
from scripts.positive_planar import ROOT, execute, original_schedules
from scripts.positive_sfl import live_wins

name = "l/car_launch"
example = read(ROOT / "summary.json")["shared_examples"][name]
bank = live_wins(ROOT)[1] if example["source"] == "live" else original_schedules(ROOT)[name]
case = next(row for row in bank if row[:2] == (example["source"], example["index"]))
print(execute(PlanarLevel(name), *case))
```

For the full replay, use a new output directory. The historical controls are read in place.

```sh
mkdir runs/positive-check
cp reports/planar-positive/actions.npz reports/planar-positive/inputs.json runs/positive-check/
PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python reference/positive_controls.py runs/positive-check
PYTHONPATH=/work python scripts/positive_planar.py runs/positive-check
cp reports/planar-positive/live_commands.npz reports/planar-positive/live.json runs/positive-check/
PYTHONPATH=/work python scripts/positive_sfl.py runs/positive-check
PYTHONPATH=/work python scripts/positive_planar_report.py runs/positive-check
```

To rebuild the two input files from the cached policy traces, replace the first two commands with `PYTHONPATH=/work python scripts/positive_cases.py runs/positive-check` on a machine containing the original port arrays under `runs/kinetix-sfl`. To rerun the native policy, replace the second copy command with `bash scripts/positive_sfl.sh runs/positive-check` with the 1M checkpoint in that cache. The regression tests invert the discrete action encoding and compare hashes to the published SFL records without those caches.
"""
    (root / "README.md").write_text(text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=ROOT)
    report(parser.parse_args().source)
