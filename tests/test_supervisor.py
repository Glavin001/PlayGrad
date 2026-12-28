import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from playgrad import supervisor


def command(out, source):
    return [sys.executable, "-c", source, str(out / "evaluation.json")]


def terminal(out):
    return json.loads((out / "terminal.json").read_text())


def test_claim_and_publication(tmp_path):
    out = tmp_path / "job"
    cmd = command(out, """import sys,json
json.dump({"score": 1}, open(sys.argv[1], "w"))""")
    record = supervisor.run(cmd, out)
    assert record == terminal(out)
    assert record["status"] == "completed" and record["work_seconds"] == 540
    with pytest.raises(FileExistsError):
        supervisor.run(cmd, out)
    with pytest.raises(FileExistsError):
        supervisor._publish(out, {"status": "late"})
    assert terminal(out) == record


def test_stuck_process_group(tmp_path):
    out = tmp_path / "job"
    # Even a grandchild ignoring TERM must be stopped.
    cmd = ["bash", "-c", """trap '' TERM; sleep 10 & echo $! > "$1"; wait""",
           "test", str(out / "pid")]
    with pytest.raises(subprocess.TimeoutExpired):
        supervisor.run(cmd, out, 61)
    record = terminal(out)
    assert record["status"] == "timed_out" and record["returncode"] == -9
    assert record["elapsed_seconds"] < 3
    pid = (out / "pid").read_text().strip()
    try:
        assert Path(f"/proc/{pid}/stat").read_text().split()[2] in ("X", "Z")
    except FileNotFoundError:
        pass  # reaped by Docker's init


def test_slow_update(tmp_path, monkeypatch):
    out = tmp_path / "job"
    ticks = iter([0, 539.95, 540.05, 540.1])
    monkeypatch.setattr(supervisor, "time", SimpleNamespace(time=lambda: 0, monotonic=lambda: next(ticks)))
    with pytest.raises(subprocess.TimeoutExpired):
        supervisor.run(command(out, "pass"), out)
    assert terminal(out)["elapsed_seconds"] == 540.1


@pytest.mark.parametrize("script,error,status", [
    ("raise SystemExit(7)", subprocess.CalledProcessError, "failed"),
    ("pass", FileNotFoundError, "failed"),
    ("import os,signal,time; os.kill(os.getppid(),signal.SIGTERM); time.sleep(10)",
     InterruptedError, "interrupted"),
])
def test_failures(tmp_path, script, error, status):
    out = tmp_path / "job"
    with pytest.raises(error):
        supervisor.run(command(out, script), out)
    assert terminal(out)["status"] == status
    with pytest.raises(FileExistsError):
        supervisor.run(command(out, "pass"), out)


def test_budget():
    for seconds, remaining in [(601, 900), (60, 600), (120, 119)]:
        with pytest.raises(ValueError):
            supervisor.budget(seconds, remaining)


def test_failed_checkpoint_publication(tmp_path):
    out = tmp_path/"job"
    script = "from pathlib import Path; import sys; (Path(sys.argv[1])/'missing'/'ckpt').write_bytes(b'data')"
    with pytest.raises(subprocess.CalledProcessError):
        supervisor.run(command(out, script), out)
    assert terminal(out)["status"] == "failed"
