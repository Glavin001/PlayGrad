"""Cross-process replay and bounded CPU soak through playgrad.runtime.

The producer and spawned interpreter alternate one task at a time. Only the
producer's reference trajectory crosses the process boundary. The worker
restores snapshots with JSON semantics and compares all fields at every step.
No solver or scene objects are copied from the producer.
"""

import argparse
import hashlib
import json
import math
import random
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

from playgrad import runtime
from playgrad.files import sha, write


def encoded(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True)


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def done(state):
    return state["terminated"] or state["truncated"]


def check_finite(state):
    if isinstance(state, dict):
        for item in state.values():
            check_finite(item)
    elif isinstance(state, (list, tuple)):
        for item in state:
            check_finite(item)
    elif isinstance(state, float) and not math.isfinite(state):
        raise FloatingPointError("non-finite runtime state")


def sample(task, rng):
    if task.startswith("kinetix/"):
        return [rng.choice([-0.85, 0.0, 0.85]) for _ in range(4)] + [
            rng.choice([0.0, 0.7]) for _ in range(2)
        ]
    if task in (runtime.AIM, runtime.AIM2D):
        return [rng.randint(-110, 110), rng.randint(-85, 85), rng.randrange(2)]
    if task == runtime.CRAFT:
        return {
            "kind": rng.choice(
                ["wait", "book_toggle", "book_entry", "output", "inventory"]
            )
        }
    a = {"key_hold": list(rng.choice(["w", "wd", "wa", "d", "a", "s", ""]))}
    if not task.endswith(("_drive", "_drive_lane")):
        a["mouse"] = {
            "mode": "relative",
            "dx": rng.randint(-100, 100),
            "dy": rng.randint(-50, 50),
        }
        if rng.random() < 0.35:
            a["mouse_hold"] = {"button": "left"}
    return a


def intervention(task, action):
    if task.startswith("kinetix/"):
        return [-1.0 if a >= 0 else 1.0 for a in action[:4]] + [
            1.0 - v for v in action[4:]
        ]
    if task in (runtime.AIM, runtime.AIM2D):
        return [*action[:2], 1 - action[2]]
    if task == runtime.CRAFT:
        return {"kind": "wait" if action["kind"] == "book_toggle" else "book_toggle"}
    return {
        "key_hold": ["a"] if "a" not in action["key_hold"] else ["d"],
        "mouse": {"mode": "relative", "dx": 225, "dy": -120},
    }


def generate(task, count=10, horizon=32, seed=42, backend=None):
    """Keep overlapping reference windows from one or more continuing episodes."""
    trajectories = []
    rng = random.Random(seed)
    need = count
    attempts = 0
    while need:
        attempts += 1
        if attempts > count * 2:
            raise RuntimeError("could not reach enough intermediate states")
        init = seed + attempts - 1
        states = [runtime.reset(task, init, backend)]
        actions = []
        for _ in range(need + horizon):
            action = sample(task, rng)
            actions.append(action)
            states.append(runtime.step(task, states[-1], action))
            if done(states[-1]):
                break
        forks = min(need, len(states) - 2)
        if forks:
            trajectories.append(
                {"seed": init, "states": states, "actions": actions, "forks": forks}
            )
            need -= forks
    return {"task": task, "horizon": horizon, "episodes": trajectories}


def memory():
    fields = Path("/proc/self/status").read_text().splitlines()
    return int(next(line.split()[1] for line in fields if line.startswith("VmRSS:")))


@contextmanager
def diagnostics(task, row):
    if not task.startswith("kinetix/"):
        yield
        return
    import mujoco

    level = runtime.planar_level(task) if row.get("backend") == runtime.PLANAR else runtime.level(task)
    row["model_sha256"] = hashlib.sha256(level.xml.encode()).hexdigest()
    original = mujoco.mj_step
    diag = row["solver"] = {
        "substeps": 0,
        "max_contacts": 0,
        "max_constraints": 0,
        "max_iterations": 0,
        "iteration_cap_substeps": 0,
        "max_arena_bytes": 0,
        "warnings": 0,
    }

    def observe(model, data):
        original(model, data)
        iterations = int(data.solver_niter.max(initial=0))
        diag["substeps"] += 1
        diag["max_contacts"] = max(diag["max_contacts"], data.ncon)
        diag["max_constraints"] = max(diag["max_constraints"], data.nefc)
        diag["max_iterations"] = max(diag["max_iterations"], iterations)
        diag["iteration_cap_substeps"] += int(iterations >= model.opt.iterations)
        diag["max_arena_bytes"] = max(diag["max_arena_bytes"], data.maxuse_arena)
        # Level.step already raises on every MuJoCo warning.
        if len(data.warning) and any(data.warning.number):
            diag["warnings"] += 1

    try:
        mujoco.mj_step = observe
        yield
    finally:
        mujoco.mj_step = original


def transition(task, s, a, row):
    state = runtime.step(task, s, a)
    check_finite(state)
    row["steps"] += 1
    row["terminations"] += int(state["terminated"])
    row["truncations"] += int(state["truncated"])
    if task.startswith("kinetix/"):
        if state["step"] != s["step"] + 1 or state["terminated"] != bool(
            state["event"]
        ):
            raise AssertionError("inconsistent native event or clock")
        if state["truncated"] != (
            not state["terminated"]
            and state["step"] >= runtime.level(task).params["max_timesteps"]
        ):
            raise AssertionError("incorrect time limit")
        row["contact_steps"] += int(bool(state["contacts"]))
    return state


def rollout(task, s, actions, row):
    values = []
    for a in actions:
        s = transition(task, s, a, row)
        values.append(s)
        if done(s):
            break
    return values


def compare(actual, expected, task, index, branch):
    if actual == expected:
        return
    for i, (a, b) in enumerate(zip(actual, expected)):
        if a != b:
            keys = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
            raise AssertionError(
                f"{task} fork {index} {branch} step {i} differs: {keys}"
            )
    raise AssertionError(f"{task} fork {index} {branch} length mismatch")


def replay(payload, row):
    task, horizon = payload["task"], payload["horizon"]
    seen = set()
    for episode in payload["episodes"]:
        states = episode["states"]
        for i in range(1, episode["forks"] + 1):
            base = episode["actions"][i : i + horizon]
            if len(base) < horizon:
                # Complete the changed trajectory even if a baseline event ends it early.
                rng = random.Random(episode["seed"] + i)
                base += [sample(task, rng) for _ in range(horizon - len(base))]
            changed = [intervention(task, base[0]), *base[1:]]
            if base[0] == changed[0]:
                raise AssertionError("intervention was identical")
            fork = states[i]
            saved = deepcopy(fork)
            ref = states[i + 1 : i + 1 + horizon]
            a = rollout(task, fork, base, row)
            compare(a, ref, task, i, "baseline")
            b = rollout(task, fork, changed, row)
            saved_b = deepcopy(b)
            b2 = rollout(task, fork, changed, row)
            compare(b2, saved_b, task, i, "changed replay")
            a2 = rollout(task, fork, base, row)
            compare(a2, ref, task, i, "reordered baseline")
            compare(a, ref, task, i, "first sibling")
            compare(b, saved_b, task, i, "changed sibling")
            if saved != fork:
                raise AssertionError(f"mutated parent at fork {i}")
            snapshot = digest(saved)
            seen.add(snapshot)
            row["forks"].append(
                {
                    "seed": episode["seed"],
                    "decision": i,
                    "snapshot": snapshot,
                    "baseline": len(a),
                    "changed": len(b),
                    "effect": a != b,
                }
            )
    if len(seen) != len(row["forks"]):
        raise AssertionError("intermediate snapshots not distinct")


def controls(task, row):
    """Check one known inactive binding and one known positive effect."""
    if task == runtime.AIM:
        s = runtime.reset(task)
        s = transition(task, s, [0, -1000, 0], row)
        s = transition(task, s, [0, -1000, 0], row)
        idle = transition(task, s, [0, 0, 0], row)
        clamped = transition(task, s, [0, -100, 0], row)
        shot = transition(task, s, [0, 0, 1], row)
        row["controls"] = {
            "pitch_limit_inert": idle == clamped,
            "click_fires": shot["shots"] == idle["shots"] + 1,
        }
        if not all(row["controls"].values()):
            raise AssertionError("aim control fixture failed")
        return
    if task != runtime.THRUST:
        return
    s = runtime.reset(task, backend=row["backend"])
    idle = transition(task, s, [0.0] * 6, row)
    unused = transition(task, s, [1.0, 0.0, 0.0, 0.0, 0.0, 0.0], row)
    actuated = transition(task, s, [0.0, 0.0, 0.0, 0.0, 1.0, 0.0], row)
    slot = 3 * runtime.level(task).slots[4]
    row["controls"] = {
        "unused_motor_inert": idle == unused,
        "thrust_decreases_vx": actuated["v"][slot] < idle["v"][slot],
    }
    if not all(row["controls"].values()):
        raise AssertionError("thrust control fixture failed")


def verify(payload):
    task = payload["task"]
    row = {
        "task": task,
        "backend": payload.get("backend") or runtime.TASKS.get(task, "mujoco_cpu"),
        "steps": 0,
        "terminations": 0,
        "truncations": 0,
        "contact_steps": 0,
        "forks": [],
        "status": "running",
    }
    try:
        with diagnostics(task, row):
            if payload["mode"] == "replay":
                signature = digest(payload)
                replay(payload, row)
                if signature != digest(payload):
                    raise AssertionError(
                        "reference inputs or sibling snapshots mutated"
                    )
                row["reference_sha256"] = signature
                controls(task, row)
            else:
                rng = random.Random(payload["seed"])
                s = None
                while row["steps"] < payload["target"]:
                    if s is None or done(s) or row["steps"] % 128 == 0:
                        s = runtime.reset(task, rng.randrange(2**31), payload.get("backend"))
                    s = transition(task, s, sample(task, rng), row)
        row["status"] = "passed"
    except Exception as exc:  # noqa: BLE001 - report failure by ID before continuing
        row.update(status="failed", error=repr(exc))
    row["rss_kib"] = memory()
    row["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return row


def worker():
    for line in sys.stdin:
        print(encoded(verify(json.loads(line))), flush=True)


def run(tasks, count, horizon, minimum, out, backend=None):
    start = time.monotonic()
    result = {
        "revision": sha(__file__),
        "runtime": {
            str(path): sha(path) for path in sorted(Path("playgrad").rglob("*.py"))
        },
        "cgroup": {
            name: Path("/sys/fs/cgroup", name).read_text().strip()
            for name in ("cpu.max", "memory.max")
            if Path("/sys/fs/cgroup", name).exists()
        },
        "branch_order": ["baseline", "changed", "changed", "baseline"],
        "snapshots_per_task": count,
        "max_decisions": horizon,
        "minimum_steps_per_suite": minimum,
        "suites": {},
        "status": "running",
        "worker": "fresh Python interpreter, JSON references",
    }
    if backend == runtime.PLANAR:
        result["constraint_scope"] = ("MuJoCo counters describe free motion only. Contact steps count "
                                      "physical pairs in the separate ten-sweep JAX solver.")
    with subprocess.Popen(
        [sys.executable, __file__, "--worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:

        def request(payload):
            proc.stdin.write(encoded(payload) + "\n")
            proc.stdin.flush()
            answer = proc.stdout.readline()
            if not answer:
                raise RuntimeError(f"worker stopped with {proc.poll()}")
            return json.loads(answer)

        try:
            for suite in ("kinetix", "player1"):
                selected = [task for task in tasks if task.startswith(suite + "/")]
                if not selected:
                    continue
                summary = result["suites"][suite] = {
                    "steps": 0,
                    "replay": {},
                    "additional": {},
                }
                for i, task in enumerate(selected):
                    try:
                        row = request(
                            dict(generate(task, count, horizon, backend=backend), mode="replay", backend=backend)
                        )
                    except Exception as exc:  # noqa: BLE001 - keep all failed IDs
                        row = {"status": "failed", "steps": 0, "error": repr(exc)}
                    summary["replay"][task] = row
                    summary["steps"] += row["steps"]
                    print(
                        task,
                        row["status"],
                        summary["steps"],
                        row.get("error", ""),
                        flush=True,
                    )
                    if i % 8 == 0:
                        write(out, result)
                summary["replay_steps"] = summary["steps"]
                for i, task in enumerate(selected):
                    remaining = minimum - summary["steps"]
                    if remaining <= 0:
                        break
                    row = request(
                        {
                            "task": task,
                            "mode": "soak", "backend": backend,
                            "target": math.ceil(remaining / (len(selected) - i)),
                            "seed": 731 + i,
                        }
                    )
                    summary["additional"][task] = row
                    summary["steps"] += row["steps"]
                    print(
                        "extra",
                        task,
                        row["status"],
                        summary["steps"],
                        row.get("error", ""),
                        flush=True,
                    )
                    write(out, result)
                summary["passed"] = summary["steps"] >= minimum and all(
                    r["status"] == "passed"
                    for k in ("replay", "additional")
                    for r in summary[k].values()
                )
        finally:
            proc.stdin.close()
    result["seconds"] = time.monotonic() - start
    passed = (
        all(s["passed"] for s in result["suites"].values()) and proc.returncode == 0
    )
    result["status"] = "passed" if passed else "failed"
    write(out, result)
    return passed


def main():
    ids = (*runtime.TASKS, *runtime.LEVELS)
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--planar", action="store_true", help="Kinetix only, coupled planar solver")
    parser.add_argument("--task", choices=ids, action="append")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--horizon", type=int, default=32)
    parser.add_argument("--minimum", type=int, default=100000)
    parser.add_argument("--out", type=Path, default=Path("reports/soak.json"))
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    if args.count < 1 or args.horizon < 1 or args.minimum < 0:
        parser.error("positive count and horizon, nonnegative minimum required")
    if args.planar:
        ids = (runtime.THRUST, *runtime.LEVELS)
        if any(task not in ids for task in args.task or []) or args.out == Path("reports/soak.json"):
            parser.error("--planar needs a separate --out and Kinetix tasks")
    raise SystemExit(
        int(not run(args.task or ids, args.count, args.horizon, args.minimum, args.out,
                    runtime.PLANAR if args.planar else None))
    )


if __name__ == "__main__":
    main()
