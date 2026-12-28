"""Capture one warmed physical VJP, without the learner or any parameter updates.

Keep the original synchronized benchmark as a separate, uninstrumented measurement.
Archive only device timelines and optimized HLO. Exclude host activity and paths.
"""

import gzip
import hashlib
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from scripts.official_nabla import require
from scripts.planar_speed import HORIZON, WORLDS, _window


def device_events(events):
    devices = {
        e["pid"]
        for e in events
        if e.get("ph") == "M"
        and e.get("name") == "process_name"
        and "GPU" in e.get("args", {}).get("name", "").upper()
    }
    return [e for e in events if e.get("pid") in devices and e.get("ph") in ("M", "X")]


def archive(path, raw):
    path.write_bytes(gzip.compress(raw, mtime=0))
    return sha(path)


def capture(fn, args, expected, folder):
    import jax

    with tempfile.TemporaryDirectory() as root:
        with jax.profiler.trace(root):
            with jax.profiler.TraceAnnotation("PlayGrad physical VJP"):
                start = time.perf_counter()
                observed = jax.block_until_ready(fn(*args))
                duration = time.perf_counter() - start
        # No tolerance here. This must be a repeat of the very same executable.
        for x, y in zip(jax.tree.leaves(expected), jax.tree.leaves(observed), strict=True):
            np.testing.assert_array_equal(x, y)
            require(np.isfinite(y).all(), "nonfinite profile result")
        traces = list(Path(root).rglob("*.trace.json.gz"))
        require(len(traces) == 1, "missing XLA profile")
        with gzip.open(traces[0]) as f:
            events = json.load(f)["traceEvents"]
        gpu = device_events(events)
    return {
        "same_output": True,
        "profiled_s": duration,
        "record_count": len(events),
        "device_records": len(gpu),
        "trace": archive(folder / "device.json.gz", json.dumps({"traceEvents": gpu}).encode()),
    }


def profile(engine, actions, baseline, folder, diagnostics):
    import jax
    from scripts.planar_components import measure

    starts = engine.reset(WORLDS)
    commands = np.asarray(actions, np.float32)[np.arange(WORLDS) % len(actions)]
    batch = jax.device_put(np.ascontiguousarray(commands.swapaxes(0, 1)))
    args = jax.block_until_ready((starts, batch))
    exe = jax.jit(_window(engine)).lower(*args).compile()
    hlo = archive(folder / "window.hlo.gz", exe.as_text().encode())
    # Match the two original warmups. Separate compilation, host transfers
    # and trace collection from uninstrumented measurements.
    for _ in range(2):
        expected = jax.block_until_ready(exe(*args))
    (value, (_, flags)), grad = jax.device_get(expected)
    require(
        float(value) == baseline["last_loss"]
        and float(abs(grad).max()) == baseline["last_grad_abs_max"]
        and not flags.any(),
        "profile workload differs from speed check",
    )
    diagnostics()
    evidence = capture(exe, args, expected, folder)
    evidence["window_calls"] = diagnostics()
    evidence.update(
        backend=baseline["backend"],
        speed=sha(folder / "speed.json"),
        hlo=hlo,
        command_sha256=hashlib.sha256(commands.tobytes()).hexdigest(),
        shape=list(batch.shape),
        loss=float(value),
        peak_derivative=float(abs(grad).max()),
    )
    print("Window profile", evidence, flush=True)
    evidence["components"] = measure(engine, actions)
    evidence["component_calls"] = diagnostics()
    write(folder / "profile.json", evidence)
    verify_profile(folder, jax.default_backend() == "cpu")


def verify_profile(folder, cpu):
    p = read(folder / "profile.json")
    speed = read(folder / "speed.json")
    require(
        p["backend"] == speed["backend"]
        and p["shape"] == [HORIZON, WORLDS, 6]
        and p["same_output"]
        and p["record_count"] > 0
        and p["speed"] == sha(folder / "speed.json")
        and p["trace"] == sha(folder / "device.json.gz")
        and p["hlo"] == sha(folder / "window.hlo.gz")
        and p["loss"] == speed["last_loss"]
        and p["peak_derivative"] == speed["last_grad_abs_max"] > 0
        and p["components"],
        "invalid window profile",
    )
    with gzip.open(folder / "device.json.gz") as f:
        events = json.load(f)["traceEvents"]
    require(
        len(events) == p["device_records"] and events == device_events(events),
        "invalid device timeline",
    )
    parts = p["components"]
    require(
        parts["backend"] == p["backend"] and parts["worlds"] == WORLDS
        and parts["sample"]["physical_mask_differences"] == 0
        and all(parts[k]["finite"] and max(parts[k]["input_grad_peaks"]) > 0
                for k in ("free", "constraints"))
        and all(len(row["samples_s"]) == 7 and len(row["warmup_s"]) == 2
                and row["median_s"] == np.median(row["samples_s"]) > 0
                for k in ("free", "constraints")
                for row in (parts[k][x] for x in ("forward", "recorded_forward", "reverse"))),
        "invalid component measurements",
    )
    if cpu:
        require(not events and p["backend"].startswith("cpu_"), "expected CPU preflight")
    else:
        calls = p["window_calls"]
        require(
            calls["fwd_calls"] == 4 * HORIZON
            and calls["bwd_calls"] == 2 * HORIZON
            and calls["bwd_rows"] == 2 * HORIZON * WORLDS
            and calls["fwd_worlds"] == 4 * HORIZON * WORLDS,
            "unmatched physical workload",
        )
    return p
