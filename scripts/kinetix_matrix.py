"""Eight-decision paired continuous dynamics with locked section 6.1 thresholds."""
from pathlib import Path
import json
import sys

import numpy as np

from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts.kinetix_matrix_cases import FIELDS, HORIZON, SEED, SHORT, overlap, short

LIMITS = dict(smooth=.01, contact=.05, agreement=.95, reset=1e-5)
ROOT = Path("runs/kinetix-matrix")


def error(level, a, b):
    d = a-b
    return np.stack((np.linalg.norm(d[..., :2], axis=-1)/np.sqrt(50),
                     abs((d[..., 2]+np.pi) % (2*np.pi)-np.pi)/np.pi,
                     np.linalg.norm(d[..., 3:5], axis=-1)/level.params["clip_velocity"],
                     abs(d[..., 5])/level.params["clip_angular_velocity"]), axis=-1)


def physical(state):
    return np.column_stack([np.reshape(state[k], (-1, 3)) for k in ("q", "v")])


def check_reset(level, ref, actions):
    s = level.scene["env_state"]
    fields = dict(frame_skip=level.fixed["frame_skip"], limit=level.params["max_timesteps"],
                  roles=[b["role"] for b in level.bodies], gravity=np.float32(s["gravity"]),
                  motors=[j["motor_binding"] for j in s["joint"]],
                  thrusters=[t["thruster_binding"] for t in s["thruster"]],
                  joints_a=[j["a_index"] for j in s["joint"]], joints_b=[j["b_index"] for j in s["joint"]],
                  owners=[t["object_index"] for t in s["thruster"]],
                  movable=[bool(b["inverse_mass"]) for b in level.bodies])
    for key in ("polygon", "circle", "joint", "thruster"):
        fields["mask_"+key] = [x["active"] for x in s[key]]
    # Kinetix retains inactive thruster slots with historical binding 3 on two
    # unicycles. JAX gather clamps that index to the last element before masking.
    high = np.array(fields["thrusters"]) >= 2
    if np.any(high & np.asarray(fields["mask_thruster"])):
        raise ValueError("Active thruster binding exceeds action capacity")
    mapped = np.concatenate([np.clip(actions[..., fields["motors"]], -1, 1),
                             np.clip(actions[..., np.minimum(fields["thrusters"], 1)+4], 0, 1)], axis=-1)
    fields.update(mapped=mapped, actions=actions)
    mismatches = [key for key, wanted in fields.items() if not np.array_equal(wanted, ref[key])]
    ids = list(level.slots)
    peak = float(error(level, physical(level.reset()), ref["initial"][ids]).max())
    return dict(mismatches=mismatches, peak=peak, passed=not mismatches and peak <= LIMITS["reset"])


def run_cpu(level, actions):
    shape = actions.shape[:2]
    result = dict(body=np.zeros((*shape, len(level.moving), 6)), valid=np.zeros(shape, bool),
                  touched=np.zeros(shape, bool), reward=np.zeros(shape), time=np.zeros(shape, int),
                  done=np.zeros(shape, bool), success=np.zeros(shape, bool))
    restores = 0
    for i, trace in enumerate(actions):
        state = level.reset()
        if i == SHORT:
            state["step"] = level.params["max_timesteps"]-1
        if i == SHORT+1:
            idx, pos = overlap(level.scene)
            slot = level.slots[idx]*3
            state["q"][slot:slot+2] = pos.tolist()
        for t, action in enumerate(trace):
            prev = state
            state = level.step(state, action)
            if i < SHORT and t == 3:
                if state != level.step(json.loads(json.dumps(prev)), action):
                    raise ValueError("Restored decision differs")
                restores += 1
            result["body"][i, t] = physical(state)
            result["valid"][i, t] = True
            result["touched"][i, t] = bool(state["contacts"])
            result["reward"][i, t] = state["reward"]
            result["time"][i, t] = state["step"]
            result["done"][i, t] = state["terminated"] or state["truncated"]
            result["success"][i, t] = state["event"] == 1
            if result["done"][i, t]:
                break
    return result, restores


def ending(data, index, limit):
    done = np.flatnonzero(data["valid"][index] & data["done"][index])
    if not len(done):
        return "open", 0
    t = done[0]
    if data["success"][index, t]:
        return "success", int(t+1)
    return ("timeout" if data["time"][index, t] >= limit and data["reward"][index, t] == 0
            else "failure"), int(t+1)


def agreement(a, b):
    return a[0] == b[0] and abs(a[1]-b[1]) <= 1


def analyze(name, root=ROOT):
    level = Level(name)
    with np.load(root/"native"/(name+".npz"), allow_pickle=False) as arr:
        ref = dict(arr)
    a = short(name)
    reset = check_reset(level, ref, a)
    cpu, restores = run_cpu(level, a)
    dst = root/"cpu"/(name+".npz")
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **cpu)
    ref["body"] = ref["body"][:, :, list(level.slots)]
    for data in (cpu, ref):
        if not all(np.isfinite(data[key][data["valid"]]).all() for key in ("body", "reward")):
            raise FloatingPointError(name)
    valid = cpu["valid"] & ref["valid"]
    time_match = np.array_equal(cpu["time"][valid], ref["time"][valid])
    # A post-impact state remains contact-dependent, even once separated.
    touched = (cpu["touched"] & cpu["valid"]) | (ref["touched"] & ref["valid"])
    affected = np.logical_or.accumulate(touched, axis=1)
    err = error(level, cpu["body"], ref["body"])
    limit = level.params["max_timesteps"]
    pairs = [(ending(cpu, i, limit), ending(ref, i, limit)) for i in range(len(a))]
    agree = np.array([agreement(x, y) for x, y in pairs])
    boundary = {}
    for idx, label in [(SHORT, "timeout"), (SHORT+1, "terminal")]:
        x, y = pairs[idx]
        expected = x[0] == "timeout" if label == "timeout" else x[0] in ("success", "failure")
        boundary[label] = dict(cpu=x, original=y, passed=expected and x == y and x[1] == 1)
    valid[SHORT:] = False
    failures = []
    groups = {}
    for label, mask in [("smooth", valid & ~affected), ("contact", valid & affected)]:
        # Count contact-case event agreement over affected traces, including a
        # terminal mismatch that ends one trace before the other reaches contact.
        indices = affected[:SHORT].any(1) if label == "contact" else mask[:SHORT].any(1)
        data = err[mask].reshape(-1, 4)
        if not len(data):
            groups[label] = None
            continue
        p95 = np.percentile(data, 95, axis=0)
        rate = float(agree[:SHORT][indices].mean())
        groups[label] = dict(traces=int(indices.sum()), decisions=int(mask.sum()),
                             p95=dict(zip(FIELDS, p95.tolist())), event_agreement=rate,
                             passed=bool(max(p95) <= LIMITS[label] and (label == "smooth" or rate >= LIMITS["agreement"])))
        for trace, step in np.argwhere(mask & (err.max(axis=(2, 3)) > LIMITS[label])):
            failures.append((int(step), int(trace), label))
    mismatches = [dict(trace=i, cpu=x, original=y) for i, (x, y) in enumerate(pairs[:SHORT]) if not agree[i]]
    first = min(failures) if failures else None
    row = dict(reset=reset, clock_match=time_match, controls=boundary, restores=restores, **groups,
               event_mismatches=mismatches, first_field_exceedance=first,
               valid_lengths_match=np.array_equal(cpu["valid"][:SHORT], ref["valid"][:SHORT]),
               observed_terminals=sum(y[0] != "open" for x, y in pairs[:SHORT]))
    row["passes_measured_gates"] = bool(reset["passed"] and time_match and
        all(b["passed"] for b in boundary.values()) and all(g is None or g["passed"] for g in groups.values()))
    repro = None
    if first:
        t, i, label = first
        def trace(data):
            return {key: data[key][i, :t+1].tolist() for key in ("body", "time", "reward", "touched", "success", "done")}
        repro = dict(level=name, step=t+1, trace_index=i, mode=label, control=a[i, :t+1].tolist(),
                     ids=list(level.slots), initial=level.reset(), cpu=trace(cpu), original=trace(ref),
                     fields=list(FIELDS), errors=err[i, t].tolist())
    return row, repro


def summarize(levels):
    rows = [r for r in levels.values() if "error" not in r]
    return dict(levels=len(levels), paired_traces=len(rows)*SHORT, failed_runs=len(levels)-len(rows),
                reset_pass=sum(r["reset"]["passed"] for r in rows),
                clock_pass=sum(r["clock_match"] for r in rows),
                restore_checks=sum(r["restores"] for r in rows),
                event_mismatches=sum(len(r["event_mismatches"]) for r in rows),
                natural_terminals=sum(r["observed_terminals"] for r in rows),
                both_measured=sum(bool(r["smooth"] and r["contact"]) for r in rows),
                both_passed=sum(bool(r["smooth"] and r["contact"] and r["passes_measured_gates"]) for r in rows),
                measured_pass=sum(r["passes_measured_gates"] for r in rows),
                **{k: dict(measured=sum(r[k] is not None for r in rows),
                           passed=sum(r[k] is not None and r[k]["passed"] for r in rows))
                   for k in ("smooth", "contact")},
                **{k: sum(r["controls"][k]["passed"] for r in rows) for k in ("timeout", "terminal")})


def main():
    rows = {}
    repros = []
    for name in read("locks/inventory.json")["kinetix"]:
        try:
            row, repro = analyze(name)
            rows[name] = row
            if repro and not row["passes_measured_gates"]:
                repros.append(repro)
        except Exception as exc:
            rows[name] = dict(error=repr(exc))
            print(name, exc)
    summary = summarize(rows)
    print(summary)
    if repros:
        write("reports/kinetix_matrix_repro.json", min(repros, key=lambda x: x["step"]))
    write("reports/kinetix_matrix.json", dict(levels=rows, summary=summary, thresholds=LIMITS,
        seed=SEED, steps=HORIZON, traces_per_level=SHORT, scripts_sha256=sha("scripts/kinetix_matrix_cases.py"),
        scope="Continuous actions. Dynamic source IDs. Contact class starts on either engine's first physical touch.",
        caveats=["Null strata are unmeasured. A measured pass does not certify missing strata.",
                 "Terminal and timeout controls use separate aligned modified starts outside the 32 trajectories.",
                 "Event comparison uses terminal sign and one-decision tolerance. Field indices start at zero.",
                 "JSON restore replays one decision per surviving fourth step. Longer fresh-worker forks are separate."]))
    if summary["failed_runs"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
