"""Compare Kinetix fixtures to CPU planar physics via the pinned NablaPO core."""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core.config import WindowConfig
from nablapo.core.critic import init_norm, td_lambda
from nablapo.core.tree import tree_where
from nablapo.core.windows import batched, make_window

from playgrad.files import read, sha, write
from playgrad.observations import MODES, make_observer
from playgrad.official_bridge import OfficialControl, bound_actions
from playgrad.planar import PlanarLevel
from scripts.planar_probe import diagnostic

KEY = jax.random.PRNGKey(94)


def check(actual, expected, tol=3e-6):
    a, b = np.asarray(actual), np.asarray(expected)
    if a.shape != b.shape:
        raise AssertionError((a.shape, b.shape))
    if b.dtype.kind == "f":
        np.testing.assert_allclose(a, b, atol=tol, rtol=0, equal_nan=False)
        return float(np.abs(a - b).max(initial=0))
    np.testing.assert_array_equal(a, b)
    return 0.0


def obs_test(engine, x):
    """Compare actual TaskEnv pre-step actor and critic views to typed upstream arrays."""
    result = {}
    for mode in MODES:
        env = OfficialControl(engine, mode)
        s = env.reset(KEY, jnp.int32(0))

        def observe(s, env=env):
            hist, goal = env.policy_obs(s, KEY)
            return env.observe(s), hist, goal, env.critic_obs(s)

        native, hist, goal, critic = jax.jit(observe)(s)
        fields = native._asdict() if mode == "symbolic_entity" else {mode: native}
        expected = []
        for k, v in fields.items():
            ref = x["reset_" + k]
            if v.dtype != ref.dtype:
                raise AssertionError(f"{k} expected {ref.dtype}, received {v.dtype}")
            check(v, ref)
            expected.append(ref.reshape(-1))
        err = check(hist, np.concatenate(expected).astype(np.float32))
        check(critic, hist, 0)
        assert env.obs.hist_dim == env.obs.critic_dim == hist.size and goal.size == 0
        result[mode] = {
            "fields": [
                {"name": k, "shape": v.shape, "dtype": str(v.dtype)}
                for k, v in fields.items()
            ],
            "max_abs": err,
            "width": hist.size,
        }
    for key, expected in (("low", -1), ("high", 1), ("noop", 0)):
        check(x[key], np.full(6, expected))
    for auto in (False, True):
        check(
            bound_actions(engine.level, jnp.asarray(x["command"]), auto),
            x["bound_auto" if auto else "bound"],
            0,
        )
    return result


def probes(env, x):
    level = env.level
    step = jnp.asarray(x["step"])
    s = env.batch_reset(KEY, len(step))
    rows = x["before"][:, level.ids]
    scene = s.scene._replace(
        q=jnp.array(rows[:, :, :3].reshape(len(step), -1)),
        v=jnp.array(rows[:, :, 3:].reshape(len(step), -1)),
        step=step,
        distance=jnp.asarray(x["distance"]),
    )
    return s._replace(ep=step, scene=scene)


def derivatives(engine, x):
    """No policy. Differentiate one warm decision at fixed control and state."""

    def measure(live):
        env = OfficialControl(engine, live_state=live)
        s = env.reset(KEY, jnp.int32(0))
        s = s._replace(scene=s.scene._replace(distance=jnp.float32(4.1)))

        def response(u):
            a = jnp.zeros(6).at[4].set(u)
            nxt = env.step(s, a)
            return jnp.stack(
                [env.observe(nxt).sum(), nxt.scene.q[0], env.reward(s, nxt, a)[0]]
            )

        return jax.jit(jax.jacrev(response))(jnp.float32(0.7))

    detached, live = measure(False), measure(True)
    check(detached, x["jvp"], 1e-8)
    check(live[2], x["jvp"][2], 1e-8)
    assert np.all(np.abs(live) > 0)
    return {
        "fields": ["sum_observation", "green_x", "reward"],
        "original_jvp": x["jvp"].tolist(),
        "detached_vjp": detached.tolist(),
        "live_vjp": live.tolist(),
        "input": "binding 4 at 0.7, previous distance 4.1",
    }


def window(env, state, action, nxt, r, term, done):
    """A real two-decision window. Constant actions and V=2 isolate return masks."""
    gamma, lam = 0.99, 0.95
    reset = env.batch_reset(KEY, len(action))
    selected = tree_where(done, reset, nxt)
    expected2 = jax.jit(env.batch_step)(selected, action)
    second = expected2.scene.reward
    assert not np.any(env.terminated(expected2) | env.truncated(expected2))
    c = second + gamma * 2
    first = jnp.where(
        done, r + gamma * 2 * (~term), r + gamma * ((1 - lam) * 2 + lam * c)
    )
    objectives = {}
    for mask in (False, True):
        cfg = WindowConfig(
            horizon=2,
            max_episode_steps=env.limit,
            restart_value=False,
            mask_after_done=mask,
        )

        def act(p, h, g):
            return p

        def value(p, obs):
            return jnp.full((len(obs),), 2.0)

        rollout = make_window(
            env, cfg, gamma, (act, None, None), value, record_pre=True
        )
        loss, (final, out) = jax.jit(rollout)(
            action, None, init_norm(env.obs.hist_dim), state, reset, KEY, {}
        )
        check(out["cobs_pre"][0], jax.vmap(env.critic_obs)(state))
        check(out["cobs_pre"][1], jax.vmap(env.critic_obs)(selected))
        check(out["cobs"][0], jax.vmap(env.critic_obs)(nxt))
        check(final.ep, expected2.ep)
        check(out["r"], jnp.stack([r, second]))
        check(out["done"][0], done)
        check(out["term"][0], term)
        ret = td_lambda(out["r"], out["term"], out["done"], out["v2"], gamma, lam)
        check(ret, jnp.stack([first, c]))
        objective = jnp.where(
            done, r + gamma * 2 * (~term) + (0 if mask else c), r + gamma * c
        )
        check(-loss, objective.mean())
        objectives[str(mask).lower()] = float(-loss)
    return {
        "horizon": 2,
        "gamma": gamma,
        "lam": lam,
        "value": 2.0,
        "noise": 0.0,
        "restart_value": False,
        "objective_by_mask_after_done": objectives,
        "td_lambda_first": first.tolist(),
    }


def transitions(env, x):
    level = env.level
    state = probes(env, x)
    f = batched(env, env.tables())
    action = jnp.asarray(x["actions"])
    nxt = jax.jit(f["step"])(state, action)
    r, terms = f["reward"](state, nxt, action)
    term, trunc = f["terminated"](nxt), f["truncated"](nxt)
    done = term | trunc
    check(r, terms["native"])
    check(done, x["done"])
    check(nxt.scene.event == 1, x["info_GoalR"])
    check(done, x["info_returned_episode"])
    check(nxt.scene.event == 1, x["info_returned_episode_solved"])
    check(jnp.where(done, nxt.ep, 0), x["info_returned_episode_lengths"])
    check(jnp.where(done, r + 0.25, 0.0), x["info_returned_episode_returns"])
    check(x["info_timestep"], np.ones(len(r)))
    check(nxt.ep, x["next_step"])
    check(nxt.scene.distance, x["next_distance"])
    err = check(r, x["reward"])
    assert np.all(x["same_auto_metrics"])
    selected = tree_where(done, env.batch_reset(KEY, len(r)), nxt)
    check(selected.ep, x["auto_step"])
    auto, _ = f["policy_obs"](selected, jax.random.split(KEY, len(r)))
    obs_err = check(auto, x["auto_obs"])
    check(f["restore"](env.compact(nxt)).scene.q, nxt.scene.q, 0)
    rows = x["after"][:, level.ids]
    q, v = [m.reshape(len(r), -1) for m in (rows[:, :, :3], rows[:, :, 3:])]
    motion = {}
    for k, y in (("q", q), ("v", v)):
        motion[k] = check(getattr(nxt.scene, k), y, 2e-5)
    # CPU MuJoCo free motion and planar constraints vs the diagnostic free step.
    mj_errors = []
    for i, a in enumerate(action):
        before = level.reset()
        before.update(
            q=state.scene.q[i].tolist(),
            v=state.scene.v[i].tolist(),
            distance=float(state.scene.distance[i]),
            step=int(state.ep[i]),
        )
        actual = level.step(before, a)
        check(actual["event"], nxt.scene.event[i])
        mj_errors.append(
            max(
                check(actual[k], getattr(nxt.scene, k)[i], 2e-5)
                for k in ("q", "v", "reward")
            )
        )
    fields = jax.jit(jax.vmap(make_observer(level, "all")))(
        nxt.scene.q, nxt.scene.v, nxt.pairs
    )
    errors = {k: check(y, x["after_" + k], 2e-5) for k, y in fields.items()}
    return {
        "labels": x["labels"].tolist(),
        "step": nxt.ep.tolist(),
        "reward": r.tolist(),
        "term": term.tolist(),
        "trunc": trunc.tolist(),
        "goal": x["info_GoalR"].tolist(),
        "reward_max_abs": err,
        "pose_velocity_max_abs": motion,
        "mujoco_max_abs": max(mj_errors),
        "auto_obs_max_abs": obs_err,
        "fields_max_abs": errors,
        "dt": env.dt,
        "limit": env.limit,
        "nabla": window(env, state, action, nxt, r, term, done),
        "gradients": derivatives(env.engine, x),
    }


def main(folder):
    index = read(folder / "original/index.json")
    assert index["capture"] == sha("reference/official_bridge.py")
    result = {
        "jax": jax.__version__,
        "backend": jax.default_backend(),
        "checks": {},
        "source": {
            f: sha(f)
            for f in (
                "playgrad/official_bridge.py",
                "scripts/official_bridge.py",
                "reference/official_bridge.py",
            )
        },
    }
    for name, ref in index["files"].items():
        path = folder / "original" / ref["file"]
        assert sha(path) == ref["sha256"]
        engine = diagnostic(PlanarLevel(name))
        with np.load(path, allow_pickle=False) as x:
            result["checks"][name] = obs_test(engine, x)
            print(name, "action and observation reset checks passed", flush=True)
            if "actions" in x:
                result["transitions"] = transitions(OfficialControl(engine), x)
                print("Transition checks passed", flush=True)
    write(folder / "checks.json", result)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
