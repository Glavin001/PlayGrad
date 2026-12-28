"""Check actions against the original Jax2D rollout before and after contact."""
import jax
import numpy as np
import optax
from flax.training.train_state import TrainState

from kinetix.util.learning import general_eval
from playgrad.files import write
from reference.kinetix_sfl_port import ATTEMPTS, HASHES, checkpoint, prepare


class Record:
    """Pass all original transitions through and record their input categories."""

    def __init__(self, env):
        self.env = env
        self.reset = env.reset

    def step(self, key, state, action, settings, initial):
        obs, nxt, reward, done, info = self.env.step(key, state, action, settings, initial)
        return obs, nxt, reward, done, {**info, "categories":action}


def run(size, agent, horizon=8):
    names, params, env, network, levels, _, settings = prepare(agent, size)
    train = TrainState.create(apply_fn=network.apply, params=params, tx=optax.identity())
    recorder = Record(env)

    def rollout(key):
        result = general_eval(key, recorder, settings, train, levels, horizon, len(names), keep_states=False)
        return result[-1]["categories"], result[3]

    root = checkpoint(agent)/"manifolds"
    key = jax.random.split(jax.random.PRNGKey(1), 3)[1]
    actions, length = jax.device_get(jax.vmap(rollout)(jax.random.split(key, ATTEMPTS)))
    actual = np.load(root/f"{size}-actions.npy", allow_pickle=False)[:horizon].transpose(1, 0, 2, 3)
    valid = (np.arange(horizon)[None, :, None] < length[:, None, :]) & (actual[..., 0] >= 0)
    match = (actions == actual).all(axis=-1) & valid
    first = int(match[:, 0].sum())
    report = dict(first_action_matches=first, attempts=ATTEMPTS*len(names), horizon=horizon,
                  shared_decisions=valid.sum(axis=(0, 2)).tolist(),
                  matching_decisions=match.sum(axis=(0, 2)).tolist(),
                  by_level={n:match[:, :, i].sum(axis=0).tolist() for i, n in enumerate(names)})
    print(agent, size, "matching actions", report["matching_decisions"], flush=True)
    if first != report["attempts"]:
        raise ValueError("Initial action mismatch")
    return report


if __name__ == "__main__":
    reports = {}
    for size in "sml":
        reports[size] = {agent:run(size, agent) for agent in HASHES}
        jax.clear_caches()
    write("reports/kinetix_sfl_prefix.json", reports)
