"""Compare the actual closed-loop policy trace with the pinned Kinetix evaluator."""
from pathlib import Path
import sys

from flax.training.train_state import TrainState
import jax
import numpy as np
import optax

from kinetix.util.learning import general_eval
from playgrad.files import read, write
from reference.ppo_device_export import BATCH, ROOT, prepare


class Record:
    """Record the sampled actions without changing Kinetix's transitions."""
    def __init__(self, env):
        self.env = env
        self.reset = env.reset

    def step(self, key, state, action, params, initial):
        obs, nxt, reward, done, info = self.env.step(key, state, action, params, initial)
        return obs, nxt, reward, done, {**info, "categories":action}


def compare(run):
    cpu = read(run/"score.json")
    with np.load(run/"rollout.npz", allow_pickle=False) as trace:
        actions = trace["categories"]
    if actions.shape != (256, BATCH, 6) or not cpu["completed"]:
        raise ValueError("Expected 20 complete PPO action streams")
    base, _, params, env, network, weights = prepare()
    levels = jax.tree.map(lambda x:x[None], base)
    actor = TrainState.create(apply_fn=network.apply, params=weights, tx=optax.identity())
    traced = Record(env)

    def play(key):
        _, _, _, lengths, info = general_eval(key, traced, params, actor, levels, 256, 1, keep_states=False)
        return info["categories"][:, 0], lengths[0], info["returned_episode_solved"][lengths[0]-1, 0]

    key = jax.random.split(jax.random.PRNGKey(1), 3)[1]
    ref_actions, lengths, wins = jax.device_get(jax.vmap(play)(jax.random.split(key, BATCH)))
    expected = read(ROOT/"evaluation.json")["checkpoints"][-1]
    np.testing.assert_allclose(wins.mean(), expected["episode_solve_rates"], atol=1e-7)
    np.testing.assert_allclose(lengths.mean(), expected["episode_lengths"])
    np.testing.assert_array_equal(actions[0], ref_actions[:, 0])
    same = (actions.swapaxes(0, 1) == ref_actions).all(axis=-1)
    shared = np.arange(256)[None, :] < np.minimum(cpu["lengths"], lengths)[:, None]
    stats = dict(playgrad=cpu, original=dict(wins=int(wins.sum()), mean_length=float(lengths.mean()),
                  lengths=lengths.tolist(), success=wins.astype(bool).tolist()),
                 matching_wins=int(((np.array(cpu["outcomes"]) == 1) == wins).sum()),
                 matching_lengths=int((lengths == cpu["lengths"]).sum()),
                 shared_decisions=int(shared.sum()), matching_actions=int((same & shared).sum()),
                 first_action_mismatch=[int(np.flatnonzero(d)[0]+1) if d.any() else None for d in shared & ~same])
    write(run/"comparison.json", stats)
    print({k:v for k,v in stats.items() if k not in ("playgrad", "original")})


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
