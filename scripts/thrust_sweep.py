"""Diagnostic sweeps on the already observed h4 development panel only."""
import numpy as np

from playgrad.files import read, write
from playgrad.physics import Thrust


def align(q, v):
    x, y = np.subtract(q[:2],q[6:8])
    vx, vy = np.subtract(v[:2],v[6:8])
    return 1/(1+4*(x*vy-y*vx)**2/(1+vy*vy)+.1*x*x)


def rollout(level, u, gap=None):
    start = level.reset(gap)
    prev = align(start["q"],start["v"])-1
    legacy, shaped, clearance = [], [], []
    for state in level.episode(u, gap):
        q, v = state["q"], state["v"]
        value = align(q,v)
        phi = value-1 if not state["terminated"] else 0.
        legacy.append(value)
        shaped.append(state["event"]+.25*(.99*phi-prev))
        prev = phi
        clearance.append(float(np.linalg.norm(np.subtract(q[:2],q[3:5]))))
    def summarize(r):
        return dict(total=float(sum(r)), discounted=float(sum(.99**i*x for i,x in enumerate(r))))
    return dict(strength=float(u), event=state["event"], decisions=len(legacy), native=state["score"],
                min_hazard_center_distance=min(clearance), alignment=summarize(legacy), progress=summarize(shaped))


def main():
    sim = Thrust()
    q = sim.reset()["q"]
    train = np.array([v["gap"] for v in read("fixtures/variants.json")])
    cases = []
    for gap in [None, *np.linspace(.55,1.55,32)]:
        # Use the same grid for every case. Only development performance is recorded.
        trials = [rollout(sim,u,gap) for u in np.linspace(0,1,41)]
        wins = [x for x in trials if x["event"]==1]
        q = sim.reset(gap)["q"]
        cases.append(dict(gap=q[0]-q[6], canonical=gap is None, wins=len(wins),
            goal_hazard_surface_separation=float(np.linalg.norm(np.subtract(q[3:5],q[6:8]))-
            sim.bodies[5]["radius"]-sim.bodies[6]["radius"]),
            max_clearance_win=max(wins, key=lambda r:r["min_hazard_center_distance"], default=None),
            trials=trials))
    result = dict(backend="mujoco_cpu", gamma=.99, cases=cases, training_size=len(train),
                  training_gaps=[float(train.min()), float(train.max())],
                  short_training=int(sum(train<=.68)), grid_solvable=sum(bool(c["wins"]) for c in cases),
                  separation="Circle surface distance at reset. Green agent is a box. Clearance uses decision-boundary centers.",
                  stationary=dict(x_gap=1, legacy_per_decision=1/1.1,
                                  note="Counterfactual zero velocity, no collision or gravity step."))
    write("reports/thrust-sweep.json",result)
    print(result["grid_solvable"],result["training_gaps"],result["short_training"])
    print([(c["gap"],c["wins"]) for c in cases[:7]])


if __name__ == "__main__":
    main()
