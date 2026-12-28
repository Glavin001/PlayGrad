"""Score a committed set of binary historical choices using stored original-game outcomes."""


import numpy as np

from playgrad.files import read, sha, write
from scripts.h4_accept import OUT, SOURCE, UPDATES, choose, gaps

FREEZE = "61b4ce7950e9dbaed6a58e5171dd357f7aba0202389f81db6738f69ea98e2a77"


def summary(rows):
    return {
        "trials": len(rows),
        "wins": sum(x["event"] == 1 for x in rows),
        "hazards": sum(x["event"] == -1 for x in rows),
        "timeouts": sum(x["event"] == 0 for x in rows),
        "mean_score": float(np.mean([x["score"] for x in rows])),
        "decisions": sum(x["steps"] for x in rows),
    }


def compare(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Invalid original outcome counts")
    gain = loss = 0
    changes = []
    for x, y in zip(a, b, strict=True):
        if (x["variant"], x["gap"]) != (y["variant"], y["gap"]):
            raise ValueError("Unpaired original starts")
        gain += int(x["event"] != 1 and y["event"] == 1)
        loss += int(x["event"] == 1 and y["event"] != 1)
        changes.append(y["score"] - x["score"])
    return {
        "gained": gain,
        "lost": loss,
        "net": gain - loss,
        "mean_score_delta": float(np.mean(changes)),
    }


def score(path=OUT / "selection.json"):
    if sha(path) != FREEZE:
        raise ValueError("Expected the frozen 16 decisions")
    selection = read(path)
    if tuple(x["update"] for x in selection["rows"]) != UPDATES:
        raise ValueError("Missing update")
    for name, digest in selection["inputs"].items():
        if sha(name) != digest:
            raise ValueError(f"Decision input differs at {name}")
    # All policy choices have been finalized and hashed before this read.
    archive = SOURCE / "original.json"
    reference = read(archive)
    if reference["source"] != sha(SOURCE / "steps.json"):
        raise ValueError("Different historical actor set")
    actors = read(SOURCE / "steps.json")["rows"]
    panels = {"base": [], "actual": [], "selected": []}
    stages = []
    saved_gaps = None
    training = []
    for decision, record in zip(selection["rows"], actors, strict=True):
        u = decision["update"]
        if record["update"] != u or decision["actors"] != sha(
            SOURCE / f"actors_{u:06d}.npz"
        ):
            raise ValueError("Unknown policy pair")
        expected = gaps(u)
        np.testing.assert_array_equal(
            expected, [row["gap"] for row in decision["base"]]
        )
        training.extend(expected)
        for k, v in choose(decision["base"], decision["actual"]).items():
            if decision[k] != v:
                raise ValueError("Decision no longer matches protocol")
        stage = reference["stages"][str(u)]
        base, actual = (stage[k]["rows"] for k in ("base", "actual"))
        if (
            len(base) != 32
            or len(actual) != 32
            or [x["variant"] for x in base] != list(range(32))
        ):
            raise ValueError("Expected 32 original starts")
        current = [x["gap"] for x in base]
        if saved_gaps is None:
            saved_gaps = current
        if saved_gaps != current:
            raise ValueError("Original gap panel changed")
        selected = stage[decision["choice"]]["rows"]
        panels["base"].extend(base)
        panels["actual"].extend(actual)
        panels["selected"].extend(selected)
        stages.append(
            {
                "update": u,
                "choice": decision["choice"],
                "training_delta": decision["delta"],
                "training_losses": len(decision["lost"]),
                "base": summary(base),
                "actual": summary(actual),
                "selected": summary(selected),
                "actual_minus_base": compare(base, actual),
                "selected_minus_base": compare(base, selected),
                "selected_minus_actual": compare(actual, selected),
            }
        )
    x = np.float32(
        read("fixtures/h4-scene.json")["env_state"]["polygon"][4]["position"][0]
    )
    sampled = x - np.float32(training)
    if len(set(sampled)) != len(training) or set(sampled).intersection(
        x - np.float32(saved_gaps)
    ):
        raise ValueError("Repeated position or development-panel overlap")
    return {
        "selection_sha256": FREEZE,
        "original_sha256": sha(archive),
        "training_only_gaps": len(training),
        "development_gaps": len(saved_gaps),
        "accepted": [x["update"] for x in stages if x["choice"] == "actual"],
        "summary": {k: summary(v) for k, v in panels.items()},
        "selected_minus_actual": compare(panels["actual"], panels["selected"]),
        "selected_minus_base": compare(panels["base"], panels["selected"]),
        "all_actual_minus_base": compare(panels["base"], panels["actual"]),
        "additional_decision_ratio": selection["decisions"] / (32 * 8 * len(UPDATES)),
        "rows": stages,
    }


if __name__ == "__main__":
    result = score()
    write(OUT / "evaluation.json", result)
    print({k: v for k, v in result.items() if k != "rows"})
