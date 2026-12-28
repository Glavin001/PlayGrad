"""Identify joint win counts only when the saved marginals force a unique table."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
MODAL = HERE.parents[2] / "modal"


def outcomes(n, native, original):
    if any(type(x) is not int or not 0 <= x <= n for x in (n, native, original)) or not n:
        raise ValueError("Invalid attempt counts")
    lower = max(0, native + original - n)
    upper = min(native, original)
    if lower != upper:
        raise ValueError(f"Shared wins can range from {lower} to {upper}, need trial data")
    return dict(both=lower, lost=native-lower, gained=original-lower,
                neither=n-native-original+lower)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(run):
    folder = RESULTS / run
    native = json.loads((folder / "simulator.json").read_text())
    original = json.loads((folder / "original.json").read_text())
    for field in ("level", "profile", "evaluation", "evaluation_seed", "attempts",
                  "steps", "dense_reward_scale", "update_sha256"):
        if native[field] != original[field]:
            raise ValueError(f"{run} mismatched {field}")
    if (native["source_run"] != run or native["backend"] != "nabla_cuda"
            or original["original_runtime"] != "Kinetix Jax2D"
            or digest(MODAL / run / "update.json") != native["update_sha256"]):
        raise ValueError(f"{run} mismatched provenance")
    pairs = []
    n = native["attempts"]
    for a, b in zip(native["checkpoints"], original["checkpoints"], strict=True):
        u = a["update"]
        if (any(a[k] != b[k] for k in ("update", "decisions", "sha256"))
                or a["sha256"] != digest(MODAL / run / f"model-{u}.msgpack")
                or (pairs and u <= pairs[-1]["update"])):
            raise ValueError(f"{run} mismatched checkpoint {u}")
        pairs.append(dict(update=u, decisions=a["decisions"], actor_sha256=a["sha256"],
                          **outcomes(n, a["wins"], b["wins"])))
    if not pairs or pairs[0]["update"] != 0:
        raise ValueError("Missing initialization")
    return dict(run=run, level=native["level"], attempts=n, pairs=pairs)


if __name__ == "__main__":
    records = [verify(f"kinetix-ppo-prefix-{i:03d}") for i in range(1, 5)]
    for record in records:
        rows = record["pairs"][1:]
        print(record["level"], len(rows), {k: sum(r[k] for r in rows)
              for k in ("both", "lost", "gained", "neither")})
    (HERE / "paired.json").write_text(json.dumps(records, indent=2) + "\n")
