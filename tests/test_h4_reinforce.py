"""Analytic checks of complete-episode gradients and interaction accounting."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts import h4_reinforce as rf


def test_discount_from_start_includes_late_rewards_and_native_timeout():
    r = np.zeros((rf.LIMIT, 2))
    r[0, 0], r[1, 0], r[2:, 0], r[-1, 1] = 1., -1., 100., 2.
    w = rf.weights(r, np.array([2, rf.LIMIT]))
    np.testing.assert_allclose(w[:2, 0], [1-rf.GAMMA, -rf.GAMMA])
    assert not w[2:, 0].any()
    np.testing.assert_allclose(w[:, 1], 2*rf.GAMMA**255)
    with pytest.raises(ValueError):
        rf.weights(r, np.array([0, rf.LIMIT]))


def test_signed_score_function_is_for_raw_gaussian_and_episode_mean():
    # Mean = 0. The second sample is beyond the physical clip.
    params = rf.actor.init(jax.random.PRNGKey(4), rf.SPEC)
    obs = jnp.zeros((2, 2, 4))
    a = jnp.array([[.1, -1.2], [.2, .5]])
    w = jnp.array([[.4, -.7], [-.3, .0]])
    grad = jax.grad(rf.loss)(params["net"], params["obs_norm"], obs, a, w, 2)
    np.testing.assert_allclose(grad[-1][1], -np.sum(a*w)/(2*rf.SIGMA**2), rtol=1.e-6)
    detached = jax.grad(rf.loss, argnums=(2, 3, 4))(params["net"], params["obs_norm"], obs, a, w, 2)
    assert all(not np.any(x) for x in detached)


def test_budget_never_cuts_a_multi_lane_batch():
    for left in range(1, rf.BUDGET+1):
        n = rf.width(left)
        assert 1 <= n <= rf.N
        assert n == 1 or n*rf.LIMIT <= left
    with pytest.raises(ValueError):
        rf.width(0)


def test_censor_only_unfinished_episodes_and_exclude_padding():
    zeros = np.zeros(rf.N)
    def advance(state, p, noise, t, live):
        event = (np.arange(rf.N) == t)*1
        return state, (np.zeros((rf.N, 4)), zeros, noise, event.astype(float), event>0, event, event>0)

    data, lengths, events, partial = rf.collect((lambda x:x, advance), None, None, np.arange(512), 2)
    assert not partial
    np.testing.assert_array_equal(lengths[:2], [1, 2])
    assert lengths.sum() == 3 and events.sum() == 2
    assert data["raw"][1, 1] == 2 and data["raw"].sum() == 3

    def wait(state, p, noise, t, live):
        return state, (np.zeros((rf.N, 4)), zeros, noise, zeros, zeros>0, zeros, zeros>0)
    _, lengths, events, partial = rf.collect((lambda x:x, wait), None, None, np.arange(16), 1)
    assert partial and lengths.sum() == 16 and events.sum() == 0


def test_matched_pool_and_archived_actor():
    variants = rf.read(rf.VARIANTS)
    ids, noise = rf.streams(len(variants))
    trial = rf.read(rf.SOURCE/"trial.json")
    assert [list(row) for row in zip([0]*rf.N, range(rf.N), ids[0])] == trial["first_starts"]
    assert noise.shape == (rf.BUDGET,)
    assert 0 <= ids.min() <= ids.max() < len(variants)
    assert np.isclose(np.std(noise), 1., atol=.02)
    template = rf.actor.init(jax.random.PRNGKey(0), rf.SPEC)
    p = rf.checkpoint.restore(rf.checkpoint.read(rf.SOURCE/"ckpt/actor_000000.npz")[0], "actor", template)
    assert sum(x.size for x in jax.tree.leaves(p["net"])) == 1249
    x = np.float32([[.8, 3.725, 0, 0]])
    np.testing.assert_allclose(rf.policy(p, x, x[..., :0]), rf.load(rf.SOURCE, 0, raw=True)(x), atol=1e-7)


@pytest.mark.parametrize("run", ("run", "dense"))
def test_rebuild_updates_from_saved_native_samples(run):
    """No simulation. Verify the recorded gradients, moments and every saved actor."""
    out = rf.Path("reports/critic-free") / run
    info = rf.read(out/"training.json")
    samples = np.load(out/"samples.npz", allow_pickle=False)
    for k, digest in info["sha256"].items():
        if run == "run" and k == "scripts/h4_reinforce.py":
            k = out.parent/"h4_reinforce-original.py.txt"
        assert rf.sha(k) == digest
    variants = rf.read(rf.VARIANTS)
    ids, z = rf.streams(len(variants))
    np.testing.assert_allclose(samples["raw"]-samples["mean"], rf.SIGMA*z, rtol=0, atol=1.e-7)
    episodes = rf.read(out/"episodes.json")
    assert info["unique_resets"] == len({e["variant"] for e in episodes})
    assert info["censored"] == sum(e["censored"] for e in episodes)
    assert info["fitted_decisions"] == sum(e["length"] for e in episodes if not e["censored"])
    template = rf.actor.init(jax.random.PRNGKey(rf.SEED), rf.SPEC)
    def network(path):
        return rf.checkpoint.restore(rf.checkpoint.read(path)[0], "actor", template)
    params = network(rf.SOURCE/"ckpt/actor_000000.npz")
    init, update = rf.make_update()
    opt = init(params["net"])
    count, spent, fitted = 1.e-4, 0, 0

    def verify_snapshots():
        nonlocal params, opt, count
        for row in info["checkpoints"]:
            if row["optimizer_steps"] != fitted:
                continue
            assert row["fitted_decisions"] == int(count) <= row["decisions"]
            path = out/f'ckpt/actor_{row["update"]:06d}.npz'
            assert row["actor_sha256"] == rf.sha(path)
            for p, q in zip(jax.tree.leaves(params), jax.tree.leaves(network(path)), strict=True):
                np.testing.assert_allclose(p, q, atol=1.e-6, rtol=1.e-5)
            if run == "dense":
                full = out/f'ckpt/full_{fitted:06d}.npz'
                assert row["full_sha256"] == rf.sha(full)
                arrays, meta = rf.checkpoint.read(full)
                assert meta["variants_sha256"] == rf.sha(rf.VARIANTS)
                assert rf.checkpoint.restore(arrays, "seed", np.int32(0)) == rf.SEED
                decisions = rf.checkpoint.restore(arrays, "decisions", np.int64(0))
                assert decisions == meta["decisions"] == row["decisions"]
                restored_count = rf.checkpoint.restore(arrays, "obs_count", np.float64(0))
                assert restored_count == count
                for name, value in rf.checkpoint.read(path)[0].items():
                    np.testing.assert_array_equal(arrays[name], value)
                restored = rf.checkpoint.restore(arrays, "opt_actor", opt)
                for p, q in zip(jax.tree.leaves(opt), jax.tree.leaves(restored), strict=True):
                    np.testing.assert_allclose(p, q, atol=1.e-6, rtol=1.e-5)
                # Rebuild the next update from this saved full snapshot.
                params, opt, count = network(full), restored, float(restored_count)

    verify_snapshots()
    for idx, b in enumerate(info["batches"]):
        assert b["start"] == spent
        rows = [e for e in episodes if e["batch"] == idx]
        n = len(rows)
        assert n == b["lanes"] == rf.width(rf.BUDGET-spent)
        assert [e["variant"] for e in rows] == ids[spent//256, :n].tolist()
        lengths = np.array([e["length"] for e in rows])
        assert lengths.sum() == b["decisions"]
        mask = np.arange(rf.LIMIT)[:, None] < np.pad(lengths, (0, rf.N-n))
        def pad(key):
            a = samples[key]
            m = np.zeros((rf.LIMIT, rf.N)+a.shape[1:], np.float32)
            m[mask] = a[spent:spent+b["decisions"]]
            return m
        reward, x, raw = map(pad, ("reward", "obs", "raw"))
        np.testing.assert_allclose(reward[:, :n].sum(axis=0, dtype=np.float64), [e["score"] for e in rows])
        mean = rf.policy(params, x, x[..., :0])[..., 0]
        np.testing.assert_allclose(mean[mask], pad("mean")[mask], atol=1.e-6, rtol=1.e-5)
        if b["incomplete"]:
            assert n == 1 and idx == len(info["batches"])-1 and "gradient_norm" not in b
        else:
            assert all(e["event"] or e["length"] == rf.LIMIT for e in rows)
            w = np.zeros_like(reward)
            w[:, :n] = rf.weights(reward[:, :n], lengths)
            net, opt, metrics = update(params["net"], params["obs_norm"], opt, x, raw, w, n, spent)
            np.testing.assert_allclose(metrics, [b["gradient_norm"], b["actor_delta_norm"], b["lr"]],
                                       rtol=2.e-5, atol=1.e-8)
            moments, count = rf.update_moments(params["obs_norm"], count, x[mask])
            params = dict(net=net, obs_norm=moments)
            fitted += 1
            verify_snapshots()
        spent += b["decisions"]
    assert fitted == info["optimizer_steps"] and spent == rf.BUDGET


def test_dense_checkpoints_change_only_export_cadence():
    root = rf.Path("reports/critic-free")
    old, new = root/"run", root/"dense"
    for filename in ("samples.npz", "episodes.json", "policy_spec.json"):
        assert rf.sha(old/filename) == rf.sha(new/filename)
    before, after = (rf.read(path/"training.json") for path in (old, new))
    for left, right in zip(before["batches"], after["batches"], strict=True):
        for batch in (left, right):
            batch.pop("elapsed_s")
        assert left == right
    old_eval, new_eval = (rf.read(path/"evaluation.json") for path in (old, new))
    assert new_eval["reference"] == old_eval["reference"]
    assert after["cadence"] == new_eval["cadence"] == "optimizer_steps"
    ticks = [0] + [b["start"] + b["decisions"] for b in after["batches"] if not b["incomplete"]]
    assert len(ticks) == after["optimizer_steps"] + 1
    assert ticks[-1] == after["fitted_decisions"] == 65520
    stages = new_eval["stages"]
    for i, (stage, tick, ck) in enumerate(zip(stages, ticks, after["checkpoints"], strict=True)):
        assert stage["update"] == i == stage["optimizer_steps"]
        assert stage["decisions"] == tick == stage["fitted_decisions"]
        assert all(stage[key] == value for key, value in ck.items())
        for panel in ("development", "fresh"):
            rows = stage[panel]["rows"]
            assert [r["gap"] for r in rows] == [r["gap"] for r in stages[0][panel]["rows"]]
            assert rf.h4_curve.summarize(rows) == stage[panel]
    for stage in old_eval["stages"]:
        step = stage["optimizer_steps"]
        matching = stages[step]
        for key in ("development", "fresh", "canonical", "fresh_start_saturation", "fitted_decisions"):
            assert matching[key] == stage[key]
        original = rf.checkpoint.read(old/f'ckpt/actor_{stage["update"]:06d}.npz')[0]
        dense = rf.checkpoint.read(new/f'ckpt/actor_{step:06d}.npz')[0]
        assert original.keys() == dense.keys()
        for key, value in original.items():
            np.testing.assert_array_equal(value, dense[key])


def test_viewer_reinforce_choices_identify_jax2d_training_and_decision_counts():
    from playgrad import agent, runtime
    from playgrad.viewer import policies
    options = policies(runtime.THRUST)
    stages = rf.read(agent.REINFORCE_RUN/"evaluation.json")["stages"]
    assert len(stages) == 9
    for stage in stages:
        k = stage["update"]
        choice = f"reinforce-{k}"
        assert "original Jax2D training" in options[choice]
        assert f'{stage["decisions"]:,} decisions' in options[choice]
        state = runtime.reset(runtime.THRUST)
        actor = rf.load(agent.REINFORCE_RUN, k)
        for _ in range(256):
            if state["terminated"] or state["truncated"]:
                break
            q, v = (np.asarray(state[name]) for name in ("q", "v"))
            x = np.concatenate((q[:2]-q[6:8], v[:2]-v[6:8]))
            a = agent.action(runtime.THRUST, state, choice)
            np.testing.assert_allclose(a, [0,0,0,0,.5*(actor(x)[0]+1),0], rtol=0, atol=1e-7)
            state = runtime.step(runtime.THRUST, state, a)
        assert agent.action(runtime.THRUST, state, choice) is None
    with pytest.raises(ValueError):
        agent.action(runtime.THRUST, runtime.reset(runtime.THRUST), "reinforce-999")
