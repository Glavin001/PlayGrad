"""Reuse one isolated CPU JAX process across online reset and curriculum batches."""
import json
import os
from pathlib import Path
import subprocess
import sys


class Session:
    """Context manager for serial calls. No environment or RNG state crosses requests."""

    def __init__(self):
        self.process = None

    def __enter__(self):
        if self.process is not None:
            raise RuntimeError("session already started")
        root = Path(__file__).resolve().parents[2]
        self.process = subprocess.Popen(
            [str(root / ".venv-kinetix/bin/python"), "-m", "playgrad.procedural.session"],
            cwd=root, env=dict(os.environ, PYTHONPATH=str(root), JAX_PLATFORMS="cpu"),
            text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self

    def __exit__(self, exc_type, exc, tb):
        process, self.process = self.process, None
        try:
            process.stdin.close()
            process.stdout.close()
            process.wait(timeout=10)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        if exc is None and process.returncode:
            raise RuntimeError(f"Generator exited with {process.returncode}")

    def _submit(self, request):
        if self.process is None:
            raise RuntimeError("start the session with a with block")
        self.process.stdin.write(json.dumps(request, allow_nan=False) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Generator exited before sending a result")
        packet = json.loads(line)
        if "error" in packet:
            raise RuntimeError(packet["error"])
        return packet

    def sample(self, *args, **kwargs):
        """Same options and return type as playgrad.procedural.sample."""
        from . import sample
        return sample(*args, **kwargs, _submit=self._submit)


def serve():
    from .worker import batch

    for line in sys.stdin:
        try:
            response = json.dumps(batch(json.loads(line)), allow_nan=False, separators=(",", ":"))
        except Exception as exc:
            response = json.dumps({"error": repr(exc)})
        print(response, flush=True)


if __name__ == "__main__":
    serve()
