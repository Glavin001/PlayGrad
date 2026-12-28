"""Verify the exported actor under stock CPU JAX, or replay with a real h4 CUDA Engine."""
import argparse
from pathlib import Path

import jax
import numpy as np

from playgrad.engine import State, batch_reset
from playgrad.files import write
from playgrad.ppo_replay import COUNT, LEVEL, evaluate, replay_cuda


def cpu(level, folder, digest, horizon):
    """A host callback for CPU validation. All transitions use public Level.step."""
    reset = level.reset()
    initial = batch_reset(reset, COUNT)
    n = len(level.bodies)
    spec = jax.tree.map(lambda x:jax.ShapeDtypeStruct(x.shape, x.dtype), initial)
    returns = (spec, jax.ShapeDtypeStruct((COUNT, n, n), np.bool_))

    def simulate(state, controls):
        mask = np.zeros((COUNT, n, n), bool)
        result = []
        for i, action in enumerate(controls):
            row = dict(reset, **{k:np.asarray(getattr(state, k)[i]).tolist() for k in State._fields})
            if row["event"] == 0:
                contacts = []
                row = level.step(row, np.asarray(action), on_substep=lambda q,v,p:contacts.append(p))
                for a, b in contacts[-1]:
                    mask[i, a, b] = mask[i, b, a] = True
            result.append(row)
        return State(*(np.asarray([r[k] for r in result], getattr(spec, k).dtype) for k in State._fields)), mask

    def advance(state, controls):
        return jax.pure_callback(simulate, returns, state, controls)

    return evaluate(level, initial, advance, folder, digest, "mujoco_cpu", horizon)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("--sha256", required=True, help="Trusted digest of the locally exported actor.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--horizon", type=int, default=256)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--fixtures", type=Path, default=Path("fixtures"))
    args = parser.parse_args()
    if args.cuda:
        from playgrad.engine import Engine, load_case
        sim = Engine(*load_case(args.fixtures))
        stats, trace = replay_cuda(sim, args.package, args.sha256, args.horizon, diagnostics=args.out)
    else:
        from playgrad.levels import Level
        from playgrad.engine import load_case
        _, scene, _ = load_case(args.fixtures)
        stats, trace = cpu(Level(LEVEL,scene=scene), args.package, args.sha256, args.horizon)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out/"rollout.npz", **trace)
    write(args.out/"score.json", stats)
    print(stats)


if __name__ == "__main__":
    main()
