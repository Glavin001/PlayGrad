"""Aligned, short-horizon diagnostics. A divergent solver never gets parity credit."""
from pathlib import Path
import numpy as np
from .files import read, write
from .levels import Level

ACTIONS = {"idle": [0.]*6, "mixed": [.6, -.8, .3, -1., .45, 1.]}


def paired(level, reference, action):
    """Reference rows include reserved fixed slots, port state uses dynamic order."""
    state = level.reset()
    rows, residuals = [], []
    for row in reference:
        if np.isnan(row).all():
            break
        if not np.isfinite(row).all():
            raise ValueError("incomplete reference sample")
        state = level.step(state, action)
        body = row[:-2].reshape(-1, 6)[list(level.slots)]
        actual = np.column_stack([np.reshape(state[k], (-1, 3)) for k in ("q", "v")])
        delta = actual - body
        p = level.scene["env_params"]
        errors = np.column_stack((np.linalg.norm(delta[:, :2], axis=1)/np.sqrt(50),
                                  abs((delta[:, 2]+np.pi) % (2*np.pi)-np.pi)/np.pi,
                                  np.linalg.norm(delta[:, 3:5], axis=1)/p["clip_velocity"],
                                  abs(delta[:, 5])/p["clip_angular_velocity"]))
        residuals.extend(errors)
        rows.append(dict(step=state["step"], contacts=state["contacts"],
                         events=[int(row[-1]), state["event"]],
                         rewards=[float(row[-2]), state["reward"]], peak=float(errors.max())))
        if state["terminated"] or state["truncated"]:
            break
    p95 = np.percentile(residuals, 95, axis=0)
    if not np.isfinite(p95).all():
        raise ValueError("nonfinite port")
    return dict(p95=dict(zip(("position","angle","velocity","angular_velocity"),p95.tolist())),
                first_event_difference=next((r["step"] for r in rows if len(set(r["events"]))>1), None),
                rows=rows)


def compare(out=Path("reports/motion.json")):
    results = {}
    with np.load("fixtures/motion.npz", allow_pickle=False) as native:
        assert set(native.files) == set(read("locks/inventory.json")["kinetix"])
        for name in sorted(native.files):
            level = Level(name)
            results[name] = {key: paired(level, rows, action) for (key, action), rows in
                             zip(ACTIONS.items(), native[name], strict=True)}
    cases = [row for v in results.values() for row in v.values()]
    summary = dict(pairs=len(cases), event_disagreements=sum(bool(r["first_event_difference"]) for r in cases),
                   above_five_percent=sum(max(r["p95"].values()) > .05 for r in cases))
    write(out,dict(actions=ACTIONS, summary=summary, levels=results, backend="mujoco_cpu",
                   reference="Jax2D", scope="Eight decisions or first terminal. Two scripts per level. No qualification."))
    return summary


if __name__ == "__main__":
    print(compare())
