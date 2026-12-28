"""One bounded local job per output path. Keep imports free of ML runtimes."""
import json
import os
from pathlib import Path
import signal
import subprocess
import time

RESERVE = 60
LIMIT = 600


def budget(seconds, remaining=LIMIT):
    if type(seconds) is not int or not RESERVE < seconds <= LIMIT:
        raise ValueError("Choose 61–600 seconds including the 60 second cleanup reserve")
    if seconds > remaining:
        raise ValueError("Batch budget exhausted")
    return seconds - RESERVE


def _publish(out, record):
    # Atomic create-only publication. A late writer cannot replace the result.
    tmp = out / f".terminal-{os.getpid()}"
    with tmp.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(tmp, out / "terminal.json")
    finally:
        tmp.unlink()


def run(cmd: list[str], out: Path, max_seconds: int = LIMIT):
    """Run a single local subprocess tree in the main thread. Never resume."""
    start = time.monotonic()
    cutoff = start + budget(max_seconds)
    cancelled = None

    def cancel(signum, frame):
        # No exception inside Popen. Wait for the new process group ID first.
        nonlocal cancelled
        cancelled = signum

    previous = {sig: signal.signal(sig, cancel) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        job = None
        record = dict(command=list(map(str, cmd)), started_unix=time.time(), max_seconds=max_seconds,
                      work_seconds=max_seconds-RESERVE, status="failed")
        try:
            job = subprocess.Popen(cmd, start_new_session=True)
            while True:
                if cancelled:
                    record["status"] = "interrupted"
                    raise InterruptedError(f"Received signal {cancelled}")
                left = cutoff - time.monotonic()
                if left <= 0:
                    record["status"] = "timed_out"
                    raise subprocess.TimeoutExpired(cmd, max_seconds-RESERVE)
                if job.returncode is not None:
                    break
                try:
                    job.wait(timeout=min(.2, left))
                except subprocess.TimeoutExpired:
                    continue
            if job.returncode:
                raise subprocess.CalledProcessError(job.returncode, cmd)
            result = json.loads((out / "evaluation.json").read_text())
            if not isinstance(result, dict) or not result:
                raise ValueError("Empty or invalid evaluation")
            record["status"] = "completed"
        except BaseException as exc:
            record["error"] = str(exc)
            raise
        finally:
            if job is not None:
                # The group leader can exit before its grandchildren.
                try:
                    os.killpg(job.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    record["returncode"] = job.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    record["status"] = "cleanup_failed"
            record["elapsed_seconds"] = time.monotonic() - start
            _publish(out, record)
        if record["status"] != "completed":
            raise RuntimeError(f"Supervisor failed: {record['status']}")
        return record
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
