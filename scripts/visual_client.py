"""Two-message wire protocol. Fixed-size RGB or a reset, no simulator metadata."""

import json
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def actor(folder, schema, batch, weights="actor"):
    # Isolated interpreter. No game packages on the search path, no environment
    # variables with labels, and only the standalone runner and weights needed.
    folder = Path(folder).resolve()
    command = [
        str(Path(".venv/bin/python").absolute()),
        "-I",
        str(folder / "visual_loop.py"),
        str(folder / f"{weights}.npz"),
        schema,
        str(batch),
    ]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd=folder,
        env={"OPENBLAS_NUM_THREADS": "1"},
    ) as p:
        if p.stdout.readline() != b"ready\n":
            raise RuntimeError("isolated actor stopped at startup")
        timings = []

        def call(raw=None):
            if raw is None:
                p.stdin.write(b"R")
                return
            start = time.perf_counter()
            p.stdin.write(b"F")
            p.stdin.write(raw)
            p.stdin.flush()
            outputs = json.loads(p.stdout.readline())
            timings.append((time.perf_counter() - start) * 1000)
            return outputs

        try:
            yield call, timings
        finally:
            p.stdin.close()
            if p.wait(timeout=5) != 0:
                raise RuntimeError("isolated actor failed")
