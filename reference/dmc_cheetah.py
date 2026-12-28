"""Replay the saved Cheetah control in original dm_control with the pinned NablaPO checker."""
import argparse
from importlib.metadata import version
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write

UPDATES = (0, 16, 32)
EPISODES = 10
SEED = 12345


def export(run, out):
    """Restore the saved MLP directly so export requires no NablaEngine environment."""
    import jax
    from nablapo.core import checkpoint
    from nablapo.nets import actor
    from nablapo.policy import load
    from nablapo.policy.spec import flat_params

    spec = read(run / "policy_spec.json")
    if spec["task"]["env"] != "cheetah-run" or spec["control"]["action_mode"] != "normalized":
        raise ValueError("Expected a normalized cheetah-run actor")
    network = actor.ActorSpec(**spec["network"])
    template = actor.init(jax.random.PRNGKey(0), network)
    samples = np.random.default_rng(712).standard_normal((64, network.hist_dim)).astype(np.float32)
    goals = np.empty((len(samples), 0), np.float32)
    records = []
    for update in UPDATES:
        path = run / f"ckpt/actor_{update:06d}.npz"
        arrays, meta = checkpoint.read(path)
        if meta["update"] != update:
            raise ValueError("Checkpoint has wrong update")
        weights = checkpoint.restore(arrays, "actor", template)
        release = out / str(update)
        release.mkdir(parents=True, exist_ok=True)
        np.savez(release / "actor.npz", **flat_params(weights))
        write(release / "policy_spec.json", spec)
        expected = actor.make(network)[0](weights, samples, goals)
        actual = load(release).act(samples, goals)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        records.append(dict(update=update, actor=meta.get("actor", "live"), checkpoint_sha256=sha(path),
                            release_sha256=sha(release / "actor.npz"),
                            max_inference_error=float(np.max(abs(actual - np.asarray(expected))))))
    write(out / "export.json", dict(policy_sha256=sha(run / "policy_spec.json"), stages=records))


def replay(releases, out):
    """The upstream checker handles resets, ordered observations, actions and rewards."""
    from nablapo.policy import load
    from tools import check_bench_policies as checker

    class Counted:
        def __init__(self, policy):
            self.policy = policy
            self.calls = 0

        def act(self, obs, goal):
            self.calls += 1
            return self.policy.act(obs, goal)

        def targets(self, action):
            target = self.policy.targets(action)
            if target.shape != (1, 6) or not np.isfinite(target).all() or (abs(target) > 1).any():
                raise ValueError("Invalid control output")
            return target

    report = read(releases / "export.json")
    report.update(task="cheetah-run", backend="dm_control", episodes=EPISODES, seed=SEED,
                  task_seeds=[SEED * 1000 + i for i in range(EPISODES)],
                  protocol="NablaPO tools/check_bench_policies.py run_dmc defaults",
                  checker_sha256=sha(checker.__file__), dependencies={
                      pkg: version(pkg) for pkg in ("dm-control", "numpy", "mujoco")},
                  source_lock_sha256=sha("locks/sources.txt"),
                  protocol_limits=[
                      "Original dm_control uses 10 seeded episodes. NablaEngine bench_nominal uses 128 different resets.",
                      "The local 32-update control is separate from the published-policy manifest.",
                  ])
    for stage in report["stages"]:
        root = releases / str(stage["update"])
        if sha(root / "actor.npz") != stage["release_sha256"]:
            raise ValueError("Export changed before replay")
        policy = Counted(load(root))
        returns = np.asarray(checker.run_dmc("cheetah-run", policy, EPISODES, SEED), np.float64)
        if policy.calls != EPISODES * 1000 or not np.isfinite(returns).all() or len(returns) != EPISODES:
            raise RuntimeError("Incomplete original Cheetah episodes")
        stage.update(returns=returns.tolist(), decisions=policy.calls, mean_return=float(returns.mean()),
                     std_return=float(returns.std()))
        print(stage["update"], stage["mean_return"], stage["std_return"], flush=True)
    delta = np.subtract(report["stages"][-1]["returns"], report["stages"][0]["returns"])
    report.update(paired_gain=float(delta.mean()), improved=int((delta > 0).sum()))
    write(out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("export", "replay"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    (export if args.operation == "export" else replay)(args.source, args.destination)
