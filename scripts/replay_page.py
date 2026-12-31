"""Build the self-contained replay page from a recording of reference.record_replay.

python -m scripts.replay_page RECORDING.json docs/replay/hopper.html
"""
import json
from pathlib import Path
import sys


def compact(d):
    """Thousandths of a unit as integers. Poses of bodies that never move are kept once."""
    n = len(d["bodies"])
    moving = [i for i in range(n) if any(f[i] != d["episodes"][0]["poses"][0][i] for e in d["episodes"] for f in e["poses"])]
    k = lambda x: round(1000 * x)  # noqa: E731
    return dict(step=d["seconds_per_step"], limit=d["limit"], moving=moving,
                bodies=[dict(v=b["vertices"], role=b["role"], fixed=b["fixed"], p=d["episodes"][0]["poses"][0][i]) for i, b in enumerate(d["bodies"])],
                episodes=[dict(label=e["label"], update=e["update"], steps=e["steps"], end=e["end"],
                               f=[[k(x) for i in moving for x in p[i]] + [k(x) for q in j for x in q] for p, j in zip(e["poses"], e["joints"])])
                          for e in d["episodes"]])


if __name__ == "__main__":
    source, out = map(Path, sys.argv[1:])
    page = Path(__file__).with_name("replay_page.html").read_text()
    assert page.count("/*RECORDING*/null") == 1
    out.write_text(page.replace("/*RECORDING*/null", json.dumps(compact(json.loads(source.read_text())), separators=(",", ":"))))
    print(out, out.stat().st_size)
