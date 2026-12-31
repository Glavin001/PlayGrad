"""Play PPO policies in original Kinetix with the same episodes, noise and unseen starts as NablaPO's (reference/stability_score.py).

python -m reference.ppo_score RUN... --scene SCENE
Writes RUN/kinetix.json. `mean` plays the Gaussian's mean, like NablaPO's deterministic actor. `sampled` draws actions as PPO does in
training. `starts` is the last policy's mean on the 256 unseen starts.
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from reference.kinetix_family_ppo import make_config
from reference.stability_score import make, make_starts


def network(scene):
    from flax.traverse_util import unflatten_dict
    from kinetix.models import make_network_from_config
    from kinetix.util.train_utils import make_env
    from kinetix.models import GeneralActorCriticRNN
    import re
    from unittest.mock import patch

    from scripts import kinetix_family_ppo
    with patch.object(kinetix_family_ppo, "LEVELS", (scene,)):  # the list is for training. Any level can be scored
        cfg, params, static = make_config(scene, "matched")
    net = make_network_from_config(make_env(cfg, static, params), params, cfg)
    hidden = GeneralActorCriticRNN.initialize_carry(1)

    def policy(p, obs, key, sampled=False):
        _, pi, _ = net.apply(p, hidden, (obs[None, None], jnp.zeros((1, 1), bool)))
        return (pi.sample(seed=key) if sampled else pi.mean())[0, 0]

    def load(path):
        with np.load(path) as z:
            return unflatten_dict({tuple(re.findall(r"\['([^']+)'\]", k)): z[k] for k in z.files})
    return policy, load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--scene", required=True)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    policy, load = network(a.scene)
    noise, copies = .05, 17
    fns = dict(mean=make(a.scene, noise, copies, policy=policy),
               sampled=make(a.scene, 0., copies, policy=lambda p, o, k: policy(p, o, k, True)))
    starts, lengths, opening = make_starts(a.scene, 256, policy=policy)
    stack = lambda ps: jax.tree.map(lambda *x: jnp.stack(x), *ps)  # noqa: E731
    for run in a.runs:
        files, out = sorted((run / "dense").glob("*.npz")), {}
        for name, fn in fns.items():
            rows = []
            for i in range(0, len(files), a.batch):
                part = files[i:i + a.batch]
                ps = [load(f) for f in part]
                e, n, r = map(np.asarray, fn(stack(ps + [ps[-1]] * (a.batch - len(ps))), jax.random.PRNGKey(3)))
                first = 0 if name == "sampled" else 1
                rows += [dict(update=int(f.stem), event=int(e[j, 0]), steps=int(n[j, 0]), score=float(r[j, 0]),
                              noisy_goals=float((e[j, first:] == 1).mean()), noisy_hazards=float((e[j, first:] == -1).mean()))
                         for j, f in enumerate(part)]
            out[name] = rows
        v, g, h = map(np.asarray, starts(stack([load(files[-1])]), lengths, opening, jnp.array([False])))
        out["starts"] = dict(update=int(files[-1].stem), starts=int(v.sum()), goals=int((g & v).sum()), hazards=int((h & v).sum()))
        (run / "kinetix.json").write_text(json.dumps(dict(scene=a.scene, simulator="Kinetix/Jax2D", noise=noise, copies=copies - 1, **out)))
        print(run.name, "mean wins", sum(r["event"] == 1 for r in out["mean"]), "of", len(files), "starts", out["starts"], flush=True)


if __name__ == "__main__":
    main()
