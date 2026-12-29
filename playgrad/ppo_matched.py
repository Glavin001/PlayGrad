"""EXPERIMENTAL diagnostic. PPO with NablaPO's settings, to tell the settings of the two methods from the way they improve the policy.

From NablaPO's resolved recipe: discount, the critic's lambda, fixed action noise, both networks and their initialization, running input normalization, and
the value of the next state where a game runs out of time. PPO keeps its own way of improving the policy (clipped likelihood ratio over 64-step rollouts), its
optimizer and its data per update. The starts are those of `ppo_demo_starts`. Kinetix's ppo.py is not modified: every change is an exact replacement in a copy
of `make_train` in memory, which must match once.
"""
import inspect
from unittest.mock import patch

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core.critic import init_norm, normalize, update_norm

from playgrad import native_ppo_bridge, ppo_demo_starts, transfer
from scripts import kinetix_family_ppo

REPLACE = (
    # input statistics stay fixed during an update and then take in its observations, as in NablaPO
    ('extra["rms"], obs_to_use = _maybe_normalise(extra["rms"], last_obs, should_update=True)',
     '_, obs_to_use = _maybe_normalise(extra["rms"], last_obs, should_update=False)'),
    ('            train_state = update_state[0]\n',
     '            train_state = update_state[0]\n            extra = {**extra, "rms": rms_after(extra["rms"], traj_batch.obs)}\n'),
    # running out of time is not the end of the value
    ('                transition = Transition(\n',
     '                timeout, final_obs = info.pop("timeout"), info.pop("final_obs")\n'
     '                _, final_obs = _maybe_normalise(extra["rms"], final_obs, should_update=False)\n'
     '                _, _, v_end = train_state.apply_fn(train_state.params, hstate, (final_obs[np.newaxis], jnp.zeros_like(done)[np.newaxis]))\n'
     '                reward = reward + jnp.where(timeout, config["gamma"] * v_end.squeeze(0), 0.0)\n'
     '                transition = Transition(\n'),
)


def recipe(level):
    learner = transfer.resolved_transfer(level)[0].config.learner
    a, c = learner.actor, learner.critic
    transfer.require((a.activation, c.activation, a.init, c.init, a.norm, c.norm, c.norm_kind, c.norm_source, learner.window.truncation_value) ==
                     ("silu", "silu", "he", "he", "none", "none", "count", "pre", "next") and a.input_norm, "another NablaPO recipe than this copies")
    return learner


class Network(nn.Module):
    learner: object
    actions: int = 6

    @nn.compact
    def __call__(self, hidden, x):
        import distrax
        obs, _ = x

        def mlp(name, spec, out):
            h, plain = obs, lambda scale: lambda k, s, d=jnp.float32: jax.random.normal(k, s, d) * scale * np.sqrt(2. / s[0])
            for i, w in enumerate(spec.hidden):
                h = nn.silu(nn.Dense(w, kernel_init=plain(1.), name=f"{name}_{i}")(h))
            return nn.Dense(out, kernel_init=plain(spec.out_scale), name=f"{name}_{len(spec.hidden)}")(h)

        mean = mlp("actor", self.learner.actor, self.actions)
        pi = distrax.MultivariateNormalDiag(mean, jnp.full_like(mean, self.learner.window.act_noise))
        return hidden, pi, mlp("critic", self.learner.critic, 1)[..., 0]


class Gym(ppo_demo_starts.DemoStartGym):
    """NativeGym.step, which also reports the last observation of a game that ran out of time."""

    def step(self, key, state, action, env_params=None, override_reset_state=None):
        _, reset_key = jax.random.split(key)
        after = self._step(state, action)
        timeout = self.bridge.truncated(after)
        done = self.bridge.terminated(after) | timeout
        reward = self.bridge.reward(state, after, action)[0]
        info = {"GoalR": after.scene.event > 0, "distance": after.scene.distance, "timeout": timeout, "final_obs": self.bridge.observe(after)}
        _, reset = self.reset(reset_key, env_params, override_reset_state)
        current = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), reset, after)
        return self.bridge.observe(current), current, reward, done, info


def make_train(learner):
    from types import FunctionType

    from experiments import ppo
    eps, source = learner.critic.norm_eps, inspect.getsource(ppo.make_train)
    for old, new in REPLACE:
        transfer.require(source.count(old) == 1, "Kinetix's trainer changed")
        source = source.replace(old, new)
    initial = ppo.get_train_state_from_config
    space = dict(ppo.__dict__,
                 get_train_state_from_config=FunctionType(initial.__code__, dict(ppo.__dict__, make_network_from_config=lambda *_: Network(learner))),
                 rms_init=lambda obs: init_norm(obs.shape[-1]), rms_normalise=lambda rms, obs, flatten=None: normalize(rms, obs, eps),
                 rms_after=lambda rms, obs: update_norm(rms, obs.reshape(-1, obs.shape[-1]), None, "count"))
    exec(compile(source, "ppo_matched", "exec"), space)
    return space["make_train"]


def native_ppo(level):
    levels, learner = (level,), recipe(level)
    with (patch.object(kinetix_family_ppo, "LEVELS", levels), patch.object(native_ppo_bridge, "LEVELS", levels),
          patch.object(native_ppo_bridge, "NativeGym", Gym)):
        t = native_ppo_bridge.native_ppo(level)
    t.config.update(gamma=learner.gamma, gae_lambda=learner.critic.lam, rms_norm=True)
    begin = t.initialize

    def initialize():
        from experiments import ppo
        with patch.object(ppo, "make_train", make_train(learner)):
            return begin()
    t.initialize = initialize
    return t


class Saver:
    """Policies in NablaPO's file format, so that one scoring code plays both. `live` is the newest policy, `actor` NablaPO's running average, whose decay per
    decision is kept: one PPO update has the decisions of 32 of NablaPO's."""

    def __init__(self, level, batch):
        self.learner = recipe(level)
        self.every, self.n, self.average = batch // (self.learner.num_envs * self.learner.window.horizon), 0, None

    def update(self, state):
        p = jax.device_get(state.train_state.params["params"])
        net = lambda name: [(p[f"{name}_{i}"]["kernel"], p[f"{name}_{i}"]["bias"]) for i in range(sum(k.startswith(name) for k in p))]  # noqa: E731
        self.live, self.critic, self.norm = net("actor"), net("critic"), jax.device_get(state.extra["rms"])
        if self.average is None:
            self.average = self.live
            return
        cfg, keep = self.learner.ema, 1.
        for _ in range(self.every):
            keep *= min(cfg.decay, (1 + self.n) / (10 + self.n)) if cfg.warmup else cfg.decay
            self.n += 1
        self.average = jax.tree.map(lambda a, b: np.float32(keep * a + (1 - keep) * b), self.average, self.live)

    def save(self, path):
        out = {f"cnorm/[{i}]": np.asarray(x) for i, x in enumerate(self.norm)}
        for name, net in (("actor", self.average), ("live", self.live)):
            out |= {f"{name}/['net'][{i}][{j}]": x for i, layer in enumerate(net) for j, x in enumerate(layer)}
            out |= {f"{name}/['obs_norm'][{i}]": np.asarray(self.norm[i]) for i in range(2)}
        out |= {f"critic/[{i}][{j}]": x for i, layer in enumerate(self.critic) for j, x in enumerate(layer)}
        np.savez(path, **out)
        return all(np.isfinite(v).all() for v in out.values())
