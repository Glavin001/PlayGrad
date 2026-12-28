"""Additional full-episode replay check for the port's batched evaluator."""
from pathlib import Path
import numpy as np

from playgrad.files import read, write
from playgrad.levels import Level
from scripts.kinetix_matrix_policy import schedules


def validate(name, root):
    level = Level(name)
    record = read(root/(name+".json"))
    # Check an existing successful port script if possible. Otherwise use
    # an independent control that varies on every decision.
    idx = record["outcome"].index(1) if 1 in record["outcome"] else 80
    state = level.reset()
    positions, rewards = [], []
    for command in schedules(name)[idx]:
        state = level.step(state, command)
        positions.append(np.reshape(state["q"], (-1, 3))[:, :2])
        rewards.append(state["reward"])
        if state["terminated"] or state["truncated"]:
            break
    with np.load(root/(name+".npz"), allow_pickle=False) as data:
        delta = np.abs(data["xy"][idx, :len(positions)]-positions)
        reward_gap = np.abs(data["reward"][idx, :len(rewards)]-rewards)
    return dict(script=idx, terminal_match=bool(
                    state["event"] == record["outcome"][idx] and len(positions) == record["steps"][idx]),
                position_max_abs=float(delta.max()), reward_max_abs=float(reward_gap.max()),
                length=len(positions))


def main():
    root = Path("runs/kinetix-long")
    rows = {name: validate(name, root/"port") for name in read("locks/inventory.json")["kinetix"]}
    failed = [k for k, v in rows.items() if not v["terminal_match"] or
              v["position_max_abs"] > 1e-5 or v["reward_max_abs"] > 1e-5]
    write(root/"scalar.json", dict(levels=rows, failed=failed))
    print("Full scalar episode audit", len(rows), "failures", failed)


if __name__ == "__main__":
    main()
