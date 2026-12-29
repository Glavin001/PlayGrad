"""docs/nablapo-vs-ppo.md names every setting of both learners with its value, and the code behind it is the code that was read. Its own process, CPU."""
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT, SCENE = Path(__file__).resolve().parents[1], "l/h2_car_ramp"
UNUSED = ("wm.", "sampler.", "learner.collector.", "eval.", "run.")  # switched off by one setting that is listed, or not part of learning
READ = {  # first 16 digits of the SHA-256 of what was read
    "NablaPO/src/nablapo/core/windows.py": "fee1ae9af54a7e34", "NablaPO/src/nablapo/core/targets.py": "a5e2bf939dda3360", "NablaPO/src/nablapo/core/critic.py": "70db20cc4c98b3cc",
    "NablaPO/src/nablapo/core/trainer.py": "08ae0517c757276a", "NablaPO/src/nablapo/core/schedules.py": "431cb3529c847e7a", "NablaPO/src/nablapo/tasks/bench/env.py": "d07ce9878ae19c6a",
    "Kinetix/experiments/ppo.py": "26a4702b49547976", "Kinetix/kinetix/models/actor_critic.py": "d4b61f89c1e199a2"}


def test_audit_is_complete():
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(ROOT)}
    r = subprocess.run([sys.executable, __file__], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-5000:]


def flat(d, prefix=""):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(v, prefix + k + ".")
        else:
            yield prefix + k, v


def probe():
    from dataclasses import asdict
    from hashlib import sha256
    import tempfile
    from unittest.mock import patch

    from reference.ppo_study import native_paths
    native_paths()
    import jax
    import numpy as np
    from kinetix.environment.spaces import ActionType
    from kinetix.models.actor_critic import ActorCriticSymbolicRNN

    from playgrad import native_ppo_bridge, transfer
    from reference.kinetix_family_ppo import make_config
    from reference.update_direction import critic_of, policy_of
    from scripts import kinetix_family_ppo

    ours, theirs = (ROOT / "docs/nablapo-vs-ppo.md").read_text().split("## All settings of PPO")
    listed = lambda text: dict(re.findall(r"`([\w.]+) = ([^`]*)`", text))  # noqa: E731
    a, b = listed(ours.split("## All settings of NablaPO")[1]), listed(theirs)
    nabla = {k: str(v) for k, v in flat(asdict(transfer.resolved_transfer(SCENE)[0].config)) if k in a or not k.startswith(UNUSED)}
    assert a == nabla, set(a.items()) ^ set(nabla.items())
    assert {"wm.mode", "learner.collector.replay_steps"} <= a.keys()

    with patch.object(kinetix_family_ppo, "LEVELS", (SCENE,)):
        cfg = make_config(SCENE)[0]
    names = set(re.findall(r"`(\w+)`", theirs))
    assert not names & b.keys() and names | b.keys() == cfg.keys(), (names | b.keys()) ^ cfg.keys()
    assert b == {k: str(cfg[k]) for k in b}, [(k, b[k], cfg[k]) for k in b if b[k] != str(cfg[k])]

    now = {k: sha256((ROOT / "upstream" / k).read_bytes()).hexdigest()[:16] for k in READ}
    assert now == READ, now

    # the copy of PPO's network in reference/update_direction.py plays as the real one
    net = ActorCriticSymbolicRNN(action_dim=6, actor_depth=5, critic_depth=5, actor_width=128, critic_width=128, action_mode=ActionType.CONTINUOUS,
                                 hybrid_action_continuous_dim=0, multi_discrete_number_of_dims_per_distribution=[], activation=cfg["activation"], recurrent=False)
    x = np.random.default_rng(0).normal(size=(5, 679)).astype(np.float32)
    batch, carry = (x[None], np.zeros((1, 5), bool)), net.initialize_carry(5) if hasattr(net, "initialize_carry") else None
    with native_ppo_bridge.flax_trace_api():
        params = {"params": net.init(jax.random.PRNGKey(0), carry, batch)["params"]}
        _, pi, value = net.apply(params, carry, batch)
    with tempfile.TemporaryDirectory() as d:
        np.savez(d + "/x.npz", **{jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_leaves_with_path(params)})
        np.testing.assert_allclose(policy_of(d + "/x.npz")(x), pi.mean()[0], atol=1e-5)
        np.testing.assert_allclose(critic_of(d + "/x.npz", None)(x), value[0], atol=1e-5)
    print("ok")


if __name__ == "__main__":
    probe()
