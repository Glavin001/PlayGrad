"""Tabulate each update and held-out score, with paired scenario intervals."""

import ast
import gzip
import json
from pathlib import Path
from statistics import mean

from playgrad.files import read, sha, write
from scripts.mistline_adapt import DEST, PLAN, POINTS, SOURCE, interval, plan, summarize


def verify_archive(archive=DEST / "ppo-original.py.txt"):
    """Verify historical inputs without authorizing a run with changed code."""
    frozen = read(PLAN)
    current = plan()
    ppo = Path("playgrad/ppo.py")
    current["files"][str(ppo)] = sha(archive)
    if current != frozen or sha(PLAN) != read(DEST / "results.json")["lock_sha256"]:
        raise ValueError("Mistline adaptation archive mismatch")

    # New H4 checkpoint code changed the whole-file hash. Check every PPO
    # function used by the locked adaptation learner against the archived file.
    learner = ast.parse(Path("playgrad/mistline_ppo.py").read_text())
    used = {
        node.attr for node in ast.walk(learner)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        and node.value.id == "ppo"
    }

    def helpers(path):
        code = path.read_text()
        funcs = {node.name: ast.get_source_segment(code, node)
                 for node in ast.parse(code).body if isinstance(node, ast.FunctionDef)}
        return {name: funcs[name] for name in used}

    if not used or helpers(ppo) != helpers(archive):
        raise ValueError("Mistline PPO helpers changed")
    return frozen


def audit(root):
    verify_archive()
    report = read(root / "results.json")
    src = root / "episodes.json.gz"
    if sha(src) != report["transcript_sha256"]:
        raise ValueError("invalid log")
    logs = json.loads(gzip.decompress(src.read_bytes()))
    if report["summary"] != summarize(logs):
        raise ValueError("results inconsistent")
    data = []
    for n in POINTS:
        record = {"decisions": n}
        panels = {arm: logs["evaluation"][arm][str(n)] for arm in SOURCE}
        for arm, panel in panels.items():
            by_step = {u["decisions"]: u for u in report["training"][arm]}
            record[arm] = {
                "elapsed": by_step[n]["elapsed"] if n else 0,
                "wins": sum(e["success"] for e in panel),
                "mean_signals": mean(e["score"] for e in panel),
                "max_signals": max(e["score"] for e in panel),
                "clicks": sum(t["action"][2] for e in panel for t in e["turns"]),
                "scores": [e["score"] for e in panel],
            }
        record["shared_minus_scratch"] = {
            k: interval(
                [
                    a[k] - b[k]
                    for a, b in zip(panels["shared"], panels["scratch"], strict=True)
                ]
            )
            for k in ("success", "score")
        }
        data.append(record)
    return data


def plot(data):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="900" height="355" viewBox="0 0 900 355" role="img" aria-label="Mean hits versus target decisions and elapsed training time, evaluated on the same 32 fresh episodes">',
        '<rect width="900" height="355" fill="#f8fafc" rx="12"/><g font-family="system-ui,sans-serif" font-size="13" fill="#23354e">',
        '<text x="30" y="35" font-size="18" font-weight="bold">Mistline  /  Mean hits per eight turns</text>',
    ]
    colors = {"shared": "#116e78", "scratch": "#ad4936"}
    for i, (arm, color) in enumerate(colors.items()):
        left = 537 + 185 * i
        svg.append(
            f'<rect x="{left}" y="24" width="20" height="7" rx="3" fill="{color}"/><text x="{left + 28}" y="33">{arm.title()} start</text>'
        )
    ceiling = max(
        0.25, max(row[a]["mean_signals"] for row in data for a in SOURCE) * 1.2
    )
    ceiling = (int(ceiling * 4 + 0.9999)) / 4
    for i, title in enumerate(["Target decisions", "Elapsed training seconds"]):
        start = 76 + i * 432
        top = 76
        end = start + 335
        limit = 1000 if not i else max(r[a]["elapsed"] for a in SOURCE for r in data)

        def x(value, start=start, limit=limit):
            return start + 335 * value / limit

        def y(value, top=top):
            return top + 186 - 186 * value / ceiling

        for j in range(5):
            value = j * ceiling / 4
            v = y(value)
            svg.append(
                f'<line x1="{start}" x2="{end}" y1="{v}" y2="{v}" stroke="#cdd8e2"/><text x="{start - 10}" y="{v + 4}" text-anchor="end">{value:.3g}</text>'
            )
        for j in range(6):
            value = j * limit / 5
            svg.append(
                f'<text x="{x(value)}" y="286" text-anchor="middle">{value:.3g}</text>'
            )
        for arm, color in colors.items():
            points = [
                (
                    x(row[arm]["elapsed"] if i else row["decisions"]),
                    y(row[arm]["mean_signals"]),
                )
                for row in data
            ]
            coords = " ".join(f"{u:.2f},{v:.2f}" for u, v in points)
            svg.append(
                f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="3"/>'
            )
            for u, v in points:
                svg.append(
                    f'<circle cx="{u:.2f}" cy="{v:.2f}" r="4.2" stroke="white" stroke-width="1.3" fill="{color}"/>'
                )
        svg.append(
            f'<text x="{(start + end) / 2}" y="322" text-anchor="middle" font-weight="bold">{title}</text>'
        )
    return "\n".join(svg + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    rows = audit(DEST)
    write(DEST / "curve.json", rows)
    (DEST / "curve.svg").write_text(plot(rows))
