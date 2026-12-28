"""Attribute the six inner loops by launch count, HLO metadata and repeated CUDA graph nodes."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

from playgrad.files import read, sha, write
from scripts.official_nabla import require

JOB = "profile-wheel-001"


def intervals(rows):
    """Union elapsed GPU time, in microseconds, including overlapping streams once."""
    end = busy = 0.0
    for row in sorted(rows, key=lambda x: x["ts"]):
        start = row["ts"]
        after = start + row["dur"]
        busy += max(0.0, after - max(start, end))
        end = max(after, end)
    return busy


def breakdown(rows):
    names = Counter(r["name"] for r in rows)
    return dict(
        launches=len(rows),
        copies=names["memcpy32_post"],
        dynamic_updates=sum(v for k, v in names.items() if "dynamic_update_slice" in k),
        sum_ms=sum(r["dur"] for r in rows) / 1000,
        busy_ms=intervals(rows) / 1000,
    )


def sweeps(hlo):
    """Identify two 10-sweep loops per phase, one for each physical substep."""
    loops = defaultdict(list)
    for line in hlo.splitlines():
        if " while(" not in line or '"known_trip_count":{"n":"10"}' not in line:
            continue
        body = re.search(r"body=%([^,]+)", line)[1]
        code = hlo.split("%" + body + " (")[1].split("\n}")[0]
        ops = Counter(re.findall(r"^  (?:ROOT )?%[\w.-]+ = .*? ([\w-]+)\(", code, re.M))
        launches = {k: ops[k] for k in ("fusion", "fusion-start", "copy")}
        phase = ("record" if "rematted_computation" in line else
                 "reverse" if "transpose(jvp())" in line else "forward")
        loops[phase].append(dict(body=body, operations=launches))
    require(set(loops) == {"record", "reverse", "forward"}, "Unexpected phases")
    require(all(len(items) == 2 for items in loops.values()), "Expected two physical substeps")
    return loops


def report(root):
    probe = read(root / "profile.json")
    require(probe["hlo"] == sha(root / "window.hlo.gz")
            and probe["trace"] == sha(root / "device.json.gz"), "Timeline drift")
    with gzip.open(root / "window.hlo.gz", "rt") as stream:
        loops = sweeps(stream.read())
    with gzip.open(root / "device.json.gz") as stream:
        records = json.load(stream)["traceEvents"]
    require(len(records) == probe["device_records"] > 0, "Missing trace")
    actors = {r["tid"] for r in records if r.get("name") == "thread_name"
              and r["args"]["name"].startswith("Stream #")}
    events = [r for r in records if r["ph"] == "X"]
    require(all(r["tid"] in actors and r["args"]["hlo_module"] == "jit_objective"
                for r in events), "Unexpected trace lane or module")
    buffers = defaultdict(list)
    for event in events:
        buffers[event["args"]["hlo_op"]].append(event)
    groups = {}
    inner = set()
    occurrences = 10 * probe["shape"][0]
    for phase, pair in loops.items():
        sizes = {sum(b["operations"].values()) for b in pair}
        require(len(sizes) == 1, "Nonuniform sweep")
        width = sizes.pop()
        selected = {name for name, rows in buffers.items()
                    if name.startswith("command_buffer_") and len(rows) == width * occurrences}
        require(len(selected) == 2 and not (inner & selected), "Ambiguous loop classification")
        inner |= selected
        rows = [e for name in sorted(selected) for e in buffers[name]]
        for name in selected:
            repeats = Counter(e["args"]["cuda_graph_node_id"] for e in buffers[name])
            require(len(repeats) == width and set(repeats.values()) == {occurrences},
                    "Unexpected graph node multiplicity")
        groups[phase] = dict(**breakdown(rows), hlo=pair, buffers=sorted(selected), width=width)
    ffi = [r for r in events if r["args"]["hlo_op"].startswith("ffi_call.")]
    other = [r for r in events if r["args"]["hlo_op"] not in inner
             and not r["args"]["hlo_op"].startswith("ffi_call.")]
    groups["ffi"] = breakdown(ffi)
    groups["outside"] = breakdown(other)
    window = breakdown(events)
    window["span_ms"] = (max(r["ts"] + r["dur"] for r in events) - min(r["ts"] for r in events)) / 1000
    window["outside_sweeps_busy_ms"] = intervals(ffi + other) / 1000
    require(window["launches"] == sum(r["launches"] for r in groups.values()), "Lost events")
    return dict(groups=groups, window=window, source=sha(root / "profile.json"))


if __name__ == "__main__":
    summary = report(Path("reports/modal") / JOB / "coupled")
    write(Path("reports/official/jointed-rules") / JOB / "timeline.json", summary)
    print(summary)
