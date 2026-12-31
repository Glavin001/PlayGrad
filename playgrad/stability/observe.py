"""Host-side training evidence. Reads learner state between jitted programs and never returns anything.

Every update: outcomes, critic fit, live and EMA weight change, normalizer drift and the gap between the
action the policy took and the action the regression sees for the same observation.
Every `every` updates: both actors on disk, a noiseless native episode with predicted and realized returns,
and an exact re-evaluation of the action gradient split into its reward and critic parts.
Every `snap` updates: the complete learner state, enough to replay any later update.
"""
from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core import checkpoint


def norm(tree):
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in jax.tree.leaves(tree)))


def diff(a, b):
    return norm(jax.tree.map(jnp.subtract, a, b))


def cosine(a, b):
    return jnp.sum(a * b) / (jnp.sqrt(jnp.sum(a * a) * jnp.sum(b * b)) + 1e-30)


class Observer:
    def __init__(self, out, every=20, snap=610):
        self.out, self.every, self.snap = Path(out), every, snap
        self.rows, self.file = [], None

    def setup(self, s):
        """s: the trainer's local names once every program is built."""
        env, L, n = s["env"], s["L"], s["n"]
        W, C, act, value = L.window, L.critic, s["act_apply"], s["crit_apply"]
        from nablapo.core import critic as cm, windows
        gamma = L.gamma
        normalize = lambda c, x: cm.normalize(c, x, C.norm_eps)  # noqa: E731
        hist_dtype = s["buf"]["hist"].dtype if "hist" in s["buf"] else jnp.float32
        self.initial_actor = jax.device_get(s["actor"])
        self.env = env

        @jax.jit
        def light(old, new, ema, critic0, critic1, norm0, norm1, outs, target):
            obs = outs["cobs_pre"].reshape(-1, outs["cobs_pre"].shape[-1])
            none = jnp.zeros((obs.shape[0], 0))
            a = act(old, obs, none)                                   # what the rollout policy commanded
            # The regression's view of it. XLA on GPU deletes a convert round trip, but never reduce_precision.
            stored = jax.lax.reduce_precision(obs, 8, 7) if hist_dtype == jnp.bfloat16 else obs
            seen = act(old, stored, none)
            after = act(new, obs, none)
            sd = jnp.sqrt(norm0[1] + C.norm_eps)
            r, term, done = outs["r"], outs["term"], outs["done"]
            v = value(critic1, normalize(norm0, obs))
            y = target.reshape(-1)
            return dict(
                goals=jnp.sum(term & (r > .5)), hazards=jnp.sum(term & (r < -.5)), timeouts=jnp.sum(done & ~term),
                reward=r.mean(), action_abs=jnp.abs(a).mean(), saturated=(jnp.abs(a) > 1).mean(),
                regression_gap=jnp.sqrt(jnp.mean((seen - a) ** 2)),
                # The averages above include channels the scene ignores: five of six on Cartpole. Compare scenes with these.
                saturated_channels=(jnp.abs(a) > 1).mean(0), gap_channels=jnp.sqrt(jnp.mean((seen - a) ** 2, 0)),
                action_change=jnp.sqrt(jnp.mean((after - a) ** 2)),
                actor_step=diff(new["net"], old["net"]), actor_norm=norm(new["net"]),
                ema_gap=diff(new["net"], ema["net"]) if ema is not None else 0.,
                critic_step=diff(critic1, critic0), critic_norm=norm(critic1),
                mean_drift=jnp.sqrt(jnp.sum(((norm1[0] - norm0[0]) / sd) ** 2)),
                mean_drift_max=jnp.max(jnp.abs((norm1[0] - norm0[0]) / sd)),
                scale_drift_max=jnp.max(jnp.abs(jnp.log((norm1[1] + C.norm_eps) / (norm0[1] + C.norm_eps)))) / 2,
                value_mean=v.mean(), target_mean=y.mean(), target_min=y.min(), target_max=y.max(),
                residual_rms=jnp.sqrt(jnp.mean((v - y) ** 2)),
                obs_max=jnp.max(jnp.abs((obs - norm0[0]) / sd)))

        window = s["window"]
        zero = jax.tree.map(jnp.zeros_like, s["critic"])  # V = 0 everywhere, including the window end

        def objective(actor, critic, cnorm, start, resets, key, tables, delta):
            return window(actor, critic, cnorm, start, resets, key, tables, jnp.zeros(2), delta, None)[0]

        @jax.jit
        def deep(actor, critic, cnorm, start, probs, key, tables):
            k1, k2 = jax.random.split(key)  # the same splits as actor_step, so the same window
            resets = jax.lax.stop_gradient(s["sample_resets"](k1, probs, tables, n))
            d = jnp.zeros((W.horizon, n, env.action_dim))
            total = -jax.grad(objective, 7)(actor, critic, cnorm, start, resets, k2, tables, d)
            reward = -jax.grad(objective, 7)(actor, zero, cnorm, start, resets, k2, tables, d)
            bad = ~(jnp.isfinite(total).all(-1) & jnp.isfinite(reward).all(-1))
            total, reward = (jnp.where(bad[..., None], 0., g) for g in (total, reward))
            boot = total - reward  # the objective is linear in the values
            rows = jnp.linalg.norm(total, axis=-1)
            direct = -jax.grad(objective, 0)(actor, critic, cnorm, start, resets, k2, tables, d)["net"][0][0]
            med = jnp.nanmedian(jnp.where(rows > 0, rows, jnp.nan))
            return dict(action_grad=jnp.sqrt(jnp.sum(total ** 2)), reward_grad=jnp.sqrt(jnp.sum(reward ** 2)),
                        critic_grad=jnp.sqrt(jnp.sum(boot ** 2)), reward_critic_cos=cosine(reward, boot),
                        total_reward_cos=cosine(total, reward), row_median=med, row_max=rows.max(),
                        heavy_rows=jnp.mean(rows > 3 * med), nonfinite_rows=jnp.sum(bad),
                        channels=jnp.sqrt(jnp.sum(total ** 2, (0, 1))),
                        first_layer_param_grad=jnp.linalg.norm(direct))

        @jax.jit
        def native(actor, critic, cnorm, key):
            """Row 0 is the canonical noiseless episode. The other rows add the training action noise."""
            m = 32
            f = windows.batched(env, env.tables())
            sigma = jnp.where(jnp.arange(m) == 0, 0., W.act_noise)[:, None]

            def body(c, k):
                state, live = c
                obs = f["critic_obs"](state)
                a = act(actor, obs, jnp.zeros((m, 0)))
                nxt = f["step"](state, a + sigma * jax.random.normal(k, a.shape))
                r = f["reward"](state, nxt, a)[0]
                r = jnp.where(live, jnp.where(jnp.isfinite(r), r, 0.), 0.)
                term = f["terminated"](nxt)
                rec = (r, live, live & term, value(critic, normalize(cnorm, obs)),
                       jnp.where(live, (jnp.abs(a) > 1).mean(-1), 0.))
                return (nxt, live & ~term), rec

            start = env.batch_reset(key, m)
            _, (r, live, end, v, sat) = jax.lax.scan(body, (start, jnp.ones(m, bool)),
                                                     jax.random.split(key, env.time_limit))
            ret = jax.lax.scan(lambda g, x: (x + gamma * g, x + gamma * g), jnp.zeros(m), r, reverse=True)[1]
            last = jnp.sum(r * end, 0)
            event = jnp.where(end.any(0), jnp.where(last > 0, 1, -1), 0)
            mask = live.astype(r.dtype)
            err = (v - ret) * mask
            return dict(event=event[0], steps=live.sum(0)[0], score=r.sum(0)[0], predicted=v[0, 0], realized=ret[0, 0],
                        noisy_goals=jnp.mean(event[1:] == 1), noisy_hazards=jnp.mean(event[1:] == -1),
                        noisy_score=r.sum(0)[1:].mean(), saturated=(sat * mask).sum() / mask.sum(),
                        value_bias=err.sum() / mask.sum(), value_rmse=jnp.sqrt((err ** 2).sum() / mask.sum()))

        self.light, self.deep, self.native = light, deep, native
        self.file = open(self.out / "evidence.jsonl", "a", encoding="utf-8")

    def before(self, it, s):
        self.prev = s["actor"], s["critic"], s["cnorm"]
        self.extra = {}
        if it % self.every == 0:
            _, k1, _ = jax.random.split(s["key"], 3)
            ema = s["actor_ema"]
            self.extra = dict(
                gradient=self.deep(s["actor"], s["critic"], s["cnorm"], s["state"], s["probs"], k1, s["tables"]),
                live=self.native(s["actor"], s["critic"], s["cnorm"], jax.random.PRNGKey(7)),
                ema=self.native(ema, s["critic"], s["cnorm"], jax.random.PRNGKey(7)))
            checkpoint.save(self.out / f"dense/{it:06d}.npz", {"live": s["actor"], "actor": ema},
                            {"update": it, "env_steps": s["env_steps"]})
        if it % self.snap == 0:
            trees = {k: s[k] for k in ("actor", "actor_ema", "critic", "cnorm", "st_a", "st_c", "state", "probs",
                                       "buf", "key")}
            trees["buf"] = {k: (v.astype(jnp.float32) if v.dtype == jnp.bfloat16 else v) if hasattr(v, "dtype") else v
                            for k, v in trees["buf"].items()}  # bfloat16 has no npz type. Widening is exact.
            checkpoint.save(self.out / f"snap/{it:06d}.npz", trees,
                            {"update": it, "env_steps": s["env_steps"], "n_ema": s["n_ema"]})

    def after(self, it, s):
        row = self.light(self.prev[0], s["actor"], s["actor_ema"], self.prev[1], s["critic"], self.prev[2],
                         s["cnorm"], {k: s["outs"][k] for k in ("cobs_pre", "r", "term", "done")}, s["tgt"])
        self.rows.append((it, dict(row, regression_loss=s["gnorm"], objective=-s["loss"], critic_fit=s["cfit"],
                                   clip=s["stats"]["clip_stats"]), self.extra))
        if it % self.every == self.every - 1:
            self.flush()

    def flush(self):
        def plain(x):
            x = np.asarray(x, np.float64)
            return x.tolist() if x.ndim else (float(x) if np.isfinite(x) else None)
        for it, row, extra in jax.device_get(self.rows):
            self.file.write(json.dumps({"update": it, **jax.tree.map(plain, row), **jax.tree.map(plain, extra)}) + "\n")
        self.file.flush()
        self.rows = []
