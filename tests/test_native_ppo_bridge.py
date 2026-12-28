"""Offline upstream PPO bridge checks. The two JAX installations never share a process."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def upstream(out):
    import jax
    import numpy as np
    from experiments import ppo

    from reference.kinetix_family_ppo import make_config
    from scripts.kinetix_family_ppo import LEVELS

    assert jax.__version__ == "0.9.0" and jax.default_backend() == "cpu"
    cfg, p, s = make_config(LEVELS[0])
    env = ppo.make_env(cfg, s, p, None)
    scenes, _ = ppo.load_evaluation_levels(list(LEVELS), static_env_params_override=s)
    keys = jax.random.split(jax.random.PRNGKey(0), len(LEVELS))
    obs, _ = jax.vmap(env.reset, (0, None, 0))(keys, p, scenes)
    np.save(out, np.asarray(obs), allow_pickle=False)


def probe(out):
    # The installed Kinetix userspace supplies Hydra, Flax, Distrax and
    # their dependencies. Core's site-packages take precedence for JAX.
    sys.path.append("/work/.venv-kinetix/lib/python3.12/site-packages")
    import hashlib
    from importlib.metadata import version
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    import nablaengine
    import numpy as np
    from flax.serialization import to_bytes

    from playgrad import native_ppo_bridge as b
    from playgrad import transfer
    from playgrad.engine import State, batch_reset
    from playgrad.files import read, sha, write

    assert jax.__version__ == "0.12.0.1" and jax.default_backend() == "cpu"
    assert set(b.LEVELS) == set(transfer.FAMILY_SCENES)
    shots = Path("reports/official/families/ppo/forward-matched.json")
    ref = read(shots)
    assert ref["versions"]["jax"] == "0.9.0"
    observations = np.load(out / "reset.npy", allow_pickle=False)

    class CpuFixture:
        """Pure callback has no automatic vmap rule, as with the CUDA FFI."""

        def __init__(self, level):
            self.level = level
            self.calls = []

        def reset(self, n):
            return batch_reset(self.level.reset(), n)

        def step(self, state, action):
            return jax.pure_callback(
                self.rows, jax.tree.map(jax.ShapeDtypeStruct.like, state), state, action
            )

        def rows(self, state, action):
            self.calls.append(np.asarray(action))
            data = []
            for i, a in enumerate(action):
                old = self.level.reset()
                old.update(
                    {k: np.asarray(x[i]).tolist() for k, x in state._asdict().items()}
                )
                nxt = self.level.step(old, np.asarray(a))
                # Synthetic lane outcomes exercise reset selection independently
                # of whether the authored level can be solved in one action.
                if i == 2:
                    nxt.update(event=1, reward=1.0, distance=-1.0)
                if i == 3:
                    nxt.update(event=-1, reward=-1.0, distance=-1.0)
                if i == 4:
                    nxt["q"][0] = float("nan")
                data.append(nxt)
            return State(
                *(
                    np.asarray([row[k] for row in data], x.dtype)
                    for k, x in state._asdict().items()
                )
            )

    def first(state, obs):
        _, key = jax.random.split(state.rng[0])
        train = state.train_state
        _, pi, v = train.apply_fn(
            train.params, state.hstate, (obs[None], state.last_done[None])
        )
        a = pi.sample(seed=key)
        return a[0, 0], v[0, 0], pi.log_prob(a)[0, 0]

    forward = jax.jit(first)

    def trace_candidate(candidate):
        step, state = candidate.initialize()
        return step(state, None)

    report = {
        "versions": {
            k: version(k) for k in ("jax", "distrax", "optax", "flax", "mujoco")
        },
        "nablaengine": nablaengine.__version__,
        "ppo_sha256": b.TRAINER_SHA256,
        "matched_reference": sha(shots),
        "adapter_sha256": sha(b.__file__),
        "test_sha256": sha(__file__),
        "backend": "CPU MuJoCo step fixture",
        "accelerator_verified": False,
        "trained_updates": 0,
        "scenes": {},
    }
    keys = jax.random.split(jax.random.PRNGKey(17), 5)
    actions = jnp.asarray(
        [
            [1.25, -1.5, 0.2, 0.3, 0.4, -0.6],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.5, 0.25, 0.1, 0.2, 0.3, 0.4],
            [1.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        ]
    )
    for i, name in enumerate(b.LEVELS):
        fixture = CpuFixture(transfer.EngineTask.level(name))
        with patch.object(transfer, "Engine", return_value=fixture) as engine:
            trainer = b.native_ppo(name)
            engine.assert_called_once()
        cfg = trainer.config
        assert (
            cfg["num_train_envs"] == 2048
            and cfg["num_steps"] == 64
            and cfg["use_wandb"]
        )
        assert (
            cfg["dense_reward_scale"] == 0.1 and cfg["total_timesteps"] == 10737418240
        )
        assert cfg["num_minibatches"] == 32 and cfg["update_epochs"] == 8
        gym = trainer.gym
        obs, state = jax.vmap(gym.reset, (0, None))(keys, trainer.params)
        np.testing.assert_allclose(obs[0], observations[i], rtol=0, atol=2e-6)
        reference = ref["scenes"][name]
        np.testing.assert_array_equal(trainer.mask, reference["valid_action_mask"])
        if i == 0:
            update, initial = trainer.initialize()
            shape, metrics = jax.eval_shape(update, initial, None)
            n = sum(x.size for x in jax.tree.leaves(shape.train_state.params))
            assert n == ref["parameters"] == 253069
            assert shape.last_obs.shape == (2048, 679)
            np.testing.assert_allclose(initial.last_obs[0], obs[0], atol=2e-6)
            assert int(initial.train_state.step) == 0 and int(initial.update_step) == 0
            report["trace"] = {
                "parameters": n,
                "observation": list(shape.last_obs.shape),
                "metrics": sorted(metrics),
                "actor_and_critic_sha256": hashlib.sha256(
                    to_bytes(initial.train_state.params)
                ).hexdigest(),
                "original_actor_and_critic_sha256": ref["initial_params_sha256"],
            }
            assert (
                report["trace"]["actor_and_critic_sha256"]
                == ref["initial_params_sha256"]
            )
            report["settings"] = {
                k: cfg[k]
                for k in (
                    "seed",
                    "num_steps",
                    "num_train_envs",
                    "total_timesteps",
                    "num_minibatches",
                    "update_epochs",
                    "lr",
                    "gamma",
                    "clip_eps",
                    "vf_coef",
                    "ent_coef",
                    "gae_lambda",
                    "max_grad_norm",
                    "anneal_lr",
                    "warmup_lr",
                    "rms_norm",
                    "actor_width",
                    "actor_depth",
                    "critic_width",
                    "critic_depth",
                    "activation",
                    "recurrent_model",
                )
            }
        else:
            shape, _ = jax.eval_shape(lambda t=trainer: trace_candidate(t))
            assert shape.last_obs.shape == (2048, 679)
        with b.flax_trace_api():
            a, v, lp = forward(
                initial, jnp.broadcast_to(obs[0], initial.last_obs.shape)
            )
        # One pre-timeout row alongside continuing, goal, hazard and NaN rows.
        t = jnp.array([0, 255, 0, 0, 0], jnp.int32)
        e = state.env_state
        state = state.replace(
            env_state=e._replace(ep=t, scene=e.scene._replace(step=t)),
            episode_lengths=t,
        )
        nxt, post, reward, done, info = jax.vmap(gym.step, (0, 0, 0, None))(
            keys, state, actions, trainer.params
        )
        assert len(fixture.calls) == 1
        np.testing.assert_array_equal(fixture.calls[0], actions)
        np.testing.assert_array_equal(done, [0, 1, 1, 1, 1])
        np.testing.assert_array_equal(
            info["returned_episode_lengths"], [0, 256, 1, 1, 1]
        )
        np.testing.assert_array_equal(info["returned_episode_solved"], [0, 0, 1, 0, 0])
        np.testing.assert_array_equal(reward, [0, 0, 1, -1, 0])
        np.testing.assert_allclose(nxt[1:], obs[1:], rtol=0, atol=2e-6)
        np.testing.assert_array_equal(post.env_state.ep, [1, 0, 0, 0, 0])
        direct = fixture.level.step(fixture.level.reset(), np.asarray(actions[0]))
        np.testing.assert_allclose(
            post.env_state.scene.q[0], direct["q"], rtol=0, atol=2e-6
        )
        _, next_state, dense, _, _ = jax.vmap(gym.step, (0, 0, 0, None))(
            keys, post, -actions, trainer.params
        )
        old = fixture.level.reset()
        old.update(
            {
                k: np.asarray(x[0]).tolist()
                for k, x in post.env_state.scene._asdict().items()
            }
        )
        expected = fixture.level.step(old, -np.asarray(actions[0]))
        assert len(fixture.calls) == 2
        np.testing.assert_array_equal(fixture.calls[1], -actions)
        np.testing.assert_equal(float(dense[0]), float(np.float32(expected["reward"])))
        np.testing.assert_array_equal(
            next_state.env_state.scene.warm[0], np.asarray(expected["warm"], np.float32)
        )
        row = {
            "active_bindings": np.flatnonzero(trainer.mask).tolist(),
            "scale": cfg["dense_reward_scale"],
            "reset_max_abs": float(
                np.max(np.abs(np.asarray(obs[0]) - observations[i]))
            ),
            "first_action_max_abs": float(
                np.max(np.abs(np.asarray(a) - reference["first_action"]))
            ),
            "first_value_abs": abs(float(v) - reference["first_value"]),
            "first_log_prob_abs": abs(float(lp) - reference["first_log_prob"]),
            "batched_calls": len(fixture.calls),
            "update_shape_checked": True,
            "second_step_reward": float(dense[0]),
            "done": done.tolist(),
            "reward": reward.tolist(),
        }
        assert all(row[k] <= 2e-6 for k in row if k.endswith("_abs"))
        print(name, row, flush=True)
        report["scenes"][name] = row
    write(out / "check.json", report)


def run(folder):
    folder = Path(folder)
    root = Path.cwd()
    with TemporaryDirectory() as d:
        tmp = Path(d)
        env = dict(os.environ, JAX_PLATFORMS="cpu", WANDB_MODE="disabled")
        kinetix = f"{root}/upstream/Kinetix:{root}"
        env["PYTHONPATH"] = kinetix
        subprocess.run(
            [".venv-kinetix/bin/python", __file__, "upstream", str(tmp / "reset.npy")],
            check=True,
            timeout=100,
            env=env,
        )
        env["PYTHONPATH"] = (
            f"{root}/runs/engine-control-105:{kinetix}:{root}/upstream/NablaPO/src:{root}/upstream/NablaEngine/src"
        )
        subprocess.run(
            [".venv/bin/python", __file__, "probe", d], check=True, timeout=200, env=env
        )
        folder.mkdir(exist_ok=True, parents=True)
        (folder / "check.json").write_bytes((tmp / "check.json").read_bytes())


def test_archive_and_runtime():
    import jax
    import numpy as np
    import pytest

    from playgrad import native_ppo_bridge as b
    from playgrad.files import sha

    data = json.loads(Path("reports/official/families/bridge/check.json").read_text())
    assert data["adapter_sha256"] == sha(b.__file__)
    assert data["test_sha256"] == sha(__file__)
    assert data["matched_reference"] == sha(
        "reports/official/families/ppo/forward-matched.json"
    )
    assert data["nablaengine"] == "1.0.5" and data["trained_updates"] == 0
    assert set(data["scenes"]) == set(b.LEVELS)
    assert all(
        r["batched_calls"] == 2
        and r["reset_max_abs"] == 0
        and r["update_shape_checked"]
        for r in data["scenes"].values()
    )
    with pytest.raises(ValueError, match="approved"):
        b.native_ppo("s/h4_thrust_aim")
    with pytest.raises(RuntimeError, match="NVIDIA|1.0.5"):
        b.native_ppo(b.LEVELS[0])
    keys = jax.random.split(jax.random.PRNGKey(0), 3)
    np.testing.assert_array_equal(
        b.after_logging(keys), np.stack([jax.random.split(k)[0] for k in keys])
    )


def test_vmap_dispatches_to_single_batched_step():
    import jax
    import jax.numpy as jnp
    import numpy as np

    from playgrad.native_ppo_bridge import _batch_call

    class Probe:
        def __init__(self):
            self.calls = []

        def step(self, state, action):
            return state + action.sum()

        def batch_step(self, state, action):
            self.calls.append((state.shape, action.shape))
            return state + action.sum(-1)

    probe = Probe()
    run = jax.vmap(_batch_call(probe), in_axes=(None, 0))
    actual = run(jnp.float32(2), jnp.ones((5, 6)))
    np.testing.assert_array_equal(actual, [8] * 5)
    assert probe.calls == [((5,), (5, 6))]


if __name__ == "__main__":
    {"upstream": upstream, "probe": probe, "run": run}[sys.argv[1]](Path(sys.argv[2]))
