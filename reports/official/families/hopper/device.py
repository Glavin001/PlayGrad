"""Single, fixed Hopper witness replay. Search results are reported separately."""
import os
import sys
import time
from pathlib import Path

import jax
import numpy as np

from playgrad.files import read, sha, write
from playgrad.levels import Level
from playgrad.supervisor import run
from scripts.boundary_replay import compiled_advance, device_engine, local_stepper
from scripts.official_nabla import require
from search import HOLD, WIDTH, cpu_expand, device_expand, search

TASK = "l/mjc_hopper"
CHECK = "hopper-replay"
SOURCE = "transfer-hopper-001"
WITNESS = "93a3515c6110246263daf7e5e773d1cfae837d51d424d7f2ba8db972561685ef"


def replay(level, advance, controls, out, label):
    first = level.reset()
    tape = {"q": [first["q"]], "v": [first["v"]], "events": [], "rewards": [], "scores": [], "contacts": []}
    for action in controls:
        data = advance(action[None], np.asarray([True]))
        for k, field in zip(("q", "v", "rewards", "events", "scores", "contacts"), data, strict=True):
            tape[k].append(field[0])
        if tape["events"][-1]:
            break
    steps = len(tape["events"])
    tape = {k: np.asarray(v) for k, v in tape.items()}
    tape["actions"] = controls[:steps]
    require(all(np.isfinite(x).all() for x in tape.values()), "nonfinite motion")
    require(np.isin(tape["events"], (-1,0,1)).all() and
            (steps == len(controls) or tape["events"][-1] != 0), "invalid first endpoint")
    np.testing.assert_allclose(np.cumsum(tape["rewards"]), tape["scores"], rtol=0, atol=1e-5)
    event = {1:"goal", -1:"hazard", 0:"timeout" if steps == 256 else "prefix"}[int(tape["events"][-1])]
    path = out / (label + ".npz")
    with path.open("xb") as f:
        np.savez_compressed(f, **tape)
    summary = dict(event=event, steps=steps, score=float(tape["scores"][-1]), trace=sha(path),
                   max_torso_x=float(tape["q"][:,0].max()), final_xy=tape["q"][-1,:2].tolist())
    return summary, tape


def verify_preflight():
    files = read("bundle.json")["files"]
    pre = read("preflight.json")
    require(pre["inputs"] == {k:v for k,v in files.items() if k != "preflight.json"}
            and all(sha(k) == v for k,v in files.items())
            and pre["status"] == "completed" and pre["returncode"] == 0
            and pre["cpu"]["runtime"]["engine"] == "mujoco_cpu"
            and pre["cpu"]["witness"] == WITNESS, "CPU preflight mismatch")


def worker(out, cpu):
    t = time.monotonic()
    spec = read("official.json")
    require(
        os.environ["PLAYGRAD_CHECK"] == spec["check"] == CHECK
        and os.environ["PLAYGRAD_ENGINE"] == "control" and spec["source"] == SOURCE
        and spec["task"] == TASK and spec["version"] == "1.0.5" and spec["gpu"] == "L4"
        and jax.default_backend() == ("cpu" if cpu else "gpu")
        and sha("witness.npz") == spec["witness"] == WITNESS
        and spec["scene"] == sha(f"upstream/Kinetix/kinetix/levels/{TASK}.json"),
        "wrong device, model or source")
    level = Level(TASK)
    require(list(level.slots) == [4,5,6,7] and level.params["max_timesteps"] == 256, "wrong level")
    if cpu:
        def simulator():
            return local_stepper(level, 1)[0]
        diagnostics = dict
        runtime = local_stepper(level, 1)[2]
    else:
        verify_preflight()
        require(jax.device_count() == 1 and jax.devices()[0].device_kind == "NVIDIA L4", "wrong GPU")
        engine, diagnostics, runtime = device_engine(level, spec, False)
        def simulator():
            return compiled_advance(engine, 1)

    with np.load("witness.npz", allow_pickle=False) as ref:
        commands = ref["actions"]
        require(commands.shape == (113, 6), "wrong controls")
        result, trace = replay(level, simulator(), commands, out, "fixed")
        n = result["steps"]
        np.testing.assert_array_equal(trace["actions"], commands[:n])
        np.testing.assert_array_equal(trace["q"][0].astype(np.float32), ref["q"][0])
        delta = np.linalg.norm(trace["q"][:,:2] - ref["q"][:n+1,:2], axis=1)
        result.update(goal_matches=result["event"] == "goal",
                      same_decision=result["event"] == "goal" and n == 113,
                      torso_xy_error={str(i):float(delta[i]) for i in (1,4,8,16,32,64,96,n) if i<=n},
                      max_torso_xy_error=float(delta.max()))
    evidence = dict(check=CHECK, task=TASK, runtime=runtime, source=SOURCE, witness=WITNESS, fixed=result,
                    search=None, training=False)
    write(out / "fixed.json", result)
    if not result["goal_matches"]:
        actions, log = search(cpu_expand(level) if cpu else device_expand(engine))
        test = dict(blocks=log, width=WIDTH, hold=HOLD, replay=None, verified=False)
        if actions is not None:
            result2, _ = replay(level, simulator(), actions, out, "candidate")
            test.update(replay=result2, verified=result2["event"] == "goal",
                        proposed_length=len(actions))
            np.savez_compressed(out / "proposed.npz", actions=actions)
            test["proposed_sha256"] = sha(out / "proposed.npz")
        evidence["search"] = test
    counts = diagnostics()
    if not cpu:
        require(counts["fwd_calls"] > 0 and counts["bwd_calls"] == 0, "unexpected gradient")
    evidence.update(diagnostics=counts, seconds=time.monotonic()-t)
    write(out / "evaluation.json", evidence)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cpu-child"] and len(sys.argv) == 3:
        worker(Path(sys.argv[2]), True)
    else:
        out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
        require(out.parent == Path("/outputs") and out.name not in ("", ".", ".."), "invalid job id")
        if sys.argv[1:] == ["--child"]:
            worker(out, False)
        else:
            require(len(sys.argv) == 1, "unexpected arguments")
            left = int(float(os.environ["PLAYGRAD_DEADLINE"]) - time.monotonic())
            run([sys.executable, __file__, "--child"], out, min(240, left))
