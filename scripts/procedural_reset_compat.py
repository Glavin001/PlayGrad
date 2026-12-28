"""Recheck the reset serializer after public batch API changes, without stepping."""

import os
import subprocess
from hashlib import sha256

from playgrad.files import read, sha, write
from scripts.procedural_expanded import OUT, N


def compare(size, expected):
    command = [
        ".venv-kinetix/bin/python",
        "scripts/procedural_draws.py",
        size,
        "--count",
        str(N),
        "--bank",
        "0",
        "--mutations",
        "0",
    ]
    seen = sha256()
    rows = 0
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        env=dict(os.environ, PYTHONPATH=os.getcwd(), JAX_PLATFORMS="cpu"),
    ) as proc:
        for line in proc.stdout:
            rows += 1
            seen.update(line)
    if proc.returncode or rows != N or seen.hexdigest() != expected:
        raise ValueError(f"{size} generator drift across source revisions")
    return {"rows": rows, "sha256": seen.hexdigest()}


def verify(archive_worker, hashes):
    return {
        "archive_worker": archive_worker,
        "worker": sha("playgrad/procedural/worker.py"),
        "api": sha("playgrad/procedural/__init__.py"),
        "sizes": {k: compare(k, expected) for k, expected in hashes.items()},
    }


if __name__ == "__main__":
    summary = read(OUT / "summary.json")
    report = verify(
        summary["sources"]["playgrad/procedural/worker.py"],
        {k: row["scenes"] for k, row in summary["sizes"].items()},
    )
    write(OUT / "reset-compat.json", report)
