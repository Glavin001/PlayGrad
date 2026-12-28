"""Supplementary action probes, kept disjoint from the locked panel files."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.kinetix_matrix_policy import HORIZON, schedules, signature

PANEL = Path("reports/planar/long.json")
ARCHIVE = Path("runs/kinetix-sfl")
SOURCES = {
    "manifolds": Path("reports/kinetix_sfl.json"),
    "contacts": Path("reports/kinetix_sfl_contacts_only.json"),
}
AGENTS = ("sfl-1m-envs", "sfl-paper")
PERIODS = (3, 6, 10, 16, 24, 36, 48, 60, 84, 120)
ATTEMPTS = 20


def targets():
    panel = read(PANEL)
    if panel["summary"]["completed"] != 74 or panel["backend"] != "mujoco_cpu_planar":
        raise ValueError("Missing full planar panel")
    return {name: row["actions_sha256"] for name, row in panel["levels"].items() if not row["original"]}


def pulses():
    """A shared four-phase motor gait and paired alternating binary thrust."""
    t = np.arange(HORIZON)
    rows = []
    for half in PERIODS:
        stage = t[:, None] + np.arange(4)[None, :] * half // 2
        for direction in (1, -1):
            a = direction * (1 - 2 * ((stage // half) % 2))
            rows.append(np.column_stack((a, a[:, 0] > 0, a[:, 0] < 0)))
    return np.asarray(rows, np.float32)


def decode(raw):
    """Keep the exact prefix until -1, then use masked zeros to batch."""
    if raw.shape != (HORIZON, ATTEMPTS, 6) or raw.dtype != np.int8:
        raise ValueError("Unexpected action dimensions or storage")
    valid = raw[..., 0] >= 0
    lengths = valid.sum(0)
    if (
        (lengths == 0).any()
        or not np.array_equal(valid, np.arange(HORIZON)[:, None] < lengths)
        or (raw[~valid] != -1).any()
        or (raw[valid] < 0).any()
        or (raw[valid] >= [3, 3, 3, 3, 2, 2]).any()
    ):
        raise ValueError("Invalid active actions or padding")
    values = np.float32([0, 1, -1])[np.where(valid[..., None], raw, 0)]
    return values.transpose(1, 0, 2), lengths


def collect(out):
    levels = read("locks/inventory.json")["kinetix"]
    specs = targets()
    arrays, group = {}, {}
    archive = {key: read(path)["agents"] for key, path in SOURCES.items()}
    if len(specs) != 31:
        raise ValueError("Unexpected number of gaps")
    for name, digest in specs.items():
        if signature(schedules(name)) != digest:
            raise ValueError("Changed locked action panel")
        size = name[0]
        ids = [level for level in levels if level.startswith(size + "/")]
        values, lengths, checks = [], [], {}
        for label, src in archive.items():
            for agent in AGENTS:
                folder = ARCHIVE / agent
                if label == "manifolds":
                    folder = folder / "manifolds"
                raw = np.load(folder / f"{size}-actions.npy", allow_pickle=False)[:, :, ids.index(name)]
                sha256 = hashlib.sha256(raw.tobytes()).hexdigest()
                if sha256 != src[agent]["wins_by_id"][name]["actions_sha256"]:
                    raise ValueError(f"Changed archived prefix {name}, {label}, {agent}")
                checks[f"{label}/{agent}"] = sha256
                a, n = decode(raw)
                values.append(a)
                lengths.append(n)
        commands = np.concatenate([*values, pulses()])
        horizon = np.concatenate([*lengths, np.full(len(pulses()), HORIZON)]).astype(np.int32)
        if commands.shape != (100, 256, 6):
            raise ValueError("Incomplete probe bank")
        group[name] = {
            "archived": checks,
            "actions_sha256": signature(commands),
            "locked_actions_sha256": digest,
            "available_decisions": horizon.tolist(),
        }
        arrays[name] = commands
    out.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(out / "actions.npz", **arrays)
    write(
        out / "inputs.json",
        {
            "agents": list(AGENTS),
            "sources": {k: sha(v) for k, v in SOURCES.items()},
            "archive_sha256": sha(out / "actions.npz"),
            "levels": group,
            "periods": PERIODS,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    collect(parser.parse_args().destination)
