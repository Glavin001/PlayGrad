"""Score a reloaded closed-loop actor under native events on the selected physical backend."""
import argparse
from pathlib import Path
import numpy as np

from playgrad.files import read, write
from playgrad.inference import load


def evaluate(run, backend):
    from playgrad.levels import ThrustLevel
    from playgrad.physics import LEVEL
    sim = ThrustLevel(LEVEL, scene=read("fixtures/h4-scene.json"))
    base = sim.reset()["q"]
    gaps = [base[0]-base[6], *np.linspace(.55, 1.55, 32)]
    cases = [sim.reset(g if i else None) for i, g in enumerate(gaps)]
    if backend == "nabla_cuda":
        import jax
        import jax.numpy as jnp
        from nablaengine import jax_ffi
        from playgrad.engine import Engine, batch_reset, load_case
        engine = Engine(*load_case("fixtures"))
        template = batch_reset(cases[0], len(cases))._replace(q=jnp.float32([s["q"] for s in cases]))
        advance = jax.jit(engine.step)
        jax_ffi.read_diagnostics(reset=True)
    scores = {}
    final = read(run/"resume.json")["final_update"] if (run/"resume.json").exists() else read(run/"config.json")["values"]["run.updates"]
    for label, update in [("initial", 0), ("trained", final)]:
        policy = load(run, update)
        rows = [dict(gap=float(g), actions=[], event=0, score=0.) for g in gaps]
        active = np.ones(len(cases), bool)
        states = list(cases)
        if backend == "nabla_cuda":
            batch = template
        for t in range(sim.params["max_timesteps"]):
            if backend == "nabla_cuda":
                q, v = map(np.asarray, (batch.q, batch.v))
            else:
                q, v = [np.array([s[k] for s in states]) for k in ("q","v")]
            obs = np.column_stack([x[:, :2]-x[:, 6:8] for x in (q, v)])
            actions = np.zeros((len(rows), 6), np.float32)
            actions[:, 4] = (policy(obs)[:, 0]+1)/2
            if backend == "nabla_cuda":
                from nablapo.core.tree import tree_where
                batch = tree_where(jnp.asarray(active), advance(batch, jnp.asarray(actions)), batch)
                events, totals = map(np.asarray, (batch.event, batch.score))
            for i in np.flatnonzero(active):
                row = rows[i]
                row["actions"].append(float(actions[i,4]))
                if backend == "nabla_cuda":
                    row.update(event=int(events[i]), score=float(totals[i]))
                else:
                    s = states[i] = sim.step(states[i], actions[i])
                    row.update(event=s["event"], score=s["score"])
                active[i] = not row["event"]
            if not active.any():
                break
        write(run/f"{backend}-{label}.json", rows)
        scores[label] = dict(successes=sum(r["event"]==1 for r in rows), trials=len(rows),
                             canonical=rows[0]["event"], steps=len(rows[0]["actions"]),
                             average_score=float(np.mean([r["score"] for r in rows])))
    if backend == "nabla_cuda":
        scores["diagnostics"] = jax_ffi.read_diagnostics(reset=True)
        scores["cache_hit"] = not engine.info["built"]
    write(run/f"{backend}.json", scores)
    print(scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--backend",choices=("nabla_cuda","mujoco_cpu"),required=True)
    args = p.parse_args()
    evaluate(args.run, args.backend)
