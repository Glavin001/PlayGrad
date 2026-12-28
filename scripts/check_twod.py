"""Compare real Chromium traces with PlayGrad. Regenerate using reference/twod.py."""

from pathlib import Path
import sys
import math
from playgrad.twod import IDS, reset, step
from playgrad.files import read, write


def check(game, rows):
    seed = rows[0]["seed"]
    s = reset(game, seed)
    for i, row in enumerate(rows):
        if i:
            s = step(game, s, row["action"])
        for k in ["score", "reward", "terminated", "ticks"]:
            assert row[k] is None or math.isclose(row[k], s[k], abs_tol=1e-6), (i, k, row[k], s[k])
        for k in ("x", "y", "angle", "vx", "vy"):
            if k not in row["player"]:
                continue
            delta = s["player"][k] - row["player"][k]
            if k == "angle":
                delta = math.remainder(delta, math.tau)
            assert abs(delta) <= 1e-5, (
                i,
                k,
                s["player"],
                row["player"],
            )
        tracked = ("enemy", "obstacle", "coin", "gap", "flag", "spike", "platform", "checkpoint")
        actual = [e for e in s["entities"] if e["type"] in tracked and not e.get("collected")]
        ref = [e for e in row["entities"] if e["type"] in tracked]
        actual.sort(key=lambda e: e["type"])
        ref.sort(key=lambda e: e["type"])
        assert len(actual) == len(ref), (i, len(actual), len(ref))
        for a, b in zip(actual, ref):
            for k in ("type", "x", "y", "active", "passed", "cleared", "vx", "vy"):
                if k not in b:
                    continue
                assert a[k] == b[k] if k == "type" else math.isclose(a[k], b[k], abs_tol=1e-6), (i, k, a, b)
    return dict(seed=seed, steps=len(rows) - 1, score=s["score"], ticks=s["ticks"])


if __name__ == "__main__":
    out = {}
    for game in IDS:
        try:
            result = check(game, read(Path(sys.argv[1]) / (game.removeprefix("base_2d_") + ".json")))
        except AssertionError as exc:
            result = dict(error=str(exc))
        out[game] = result
        print(game, result)
    write(sys.argv[2] if len(sys.argv) > 2 else "reports/twod.json", out)
    if any("error" in row for row in out.values()):
        raise SystemExit(1)
