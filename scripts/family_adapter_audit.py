"""Exercise the stock FamilyControl adapter on real Level.step transitions, without CUDA."""
from functools import cache
from pathlib import Path
import argparse
import tomllib

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.core.critic import init_norm, normalize
from nablapo.nets import actor, critic

from playgrad.engine import State as Physics
from playgrad.families import digest
from playgrad.family_task import (FamilyControl, FamilyTask, anchor_constraints,
                                  commands, features, velocities)
from playgrad.files import read, sha, write
from playgrad.levels import Level
from scripts.kinetix_matrix_cases import overlap

BATCH = 16
HORIZON = 4
SEED = 90
EPS = 1e-7


class CpuStep:
    """Only translate array layouts. No simulator or reward implementation here."""
    backend = "mujoco_cpu"

    def __init__(self, level):
        self.level = level
        self.scene = level.scene
        self.count = 0

    def step(self, batch, controls):
        self.controls = np.asarray(controls)
        host = jax.device_get(batch)
        template = self.level.reset()
        self.rows = []
        for i, action in enumerate(self.controls):
            row = dict(template, **{k:np.asarray(getattr(host, k)[i]).tolist() for k in Physics._fields})
            if row["step"] >= self.level.params["max_timesteps"] or row["event"]:
                # FamilyControl must mask these lanes. Use a valid disposable
                # transition so a broken mask cannot pass via an identity step.
                row = template
            else:
                self.count += 1
            self.rows.append(self.level.step(row, action))
        return Physics(*(jnp.asarray([r[k] for r in self.rows], getattr(batch, k).dtype)
                         for k in Physics._fields))


@cache
def networks(d, n):
    cfg = tomllib.loads(Path("configs/small.toml").read_text())["learner"]
    a, c = cfg["actor"], cfg["critic"]
    spec = actor.ActorSpec(FamilyTask.actor_family, d, 0, n, hidden=tuple(a["hidden"]),
                           init=a["init"], activation=a["activation"],
                           out_scale=a["out_scale"], input_norm=a["input_norm"])
    ka, kc = jax.random.split(jax.random.PRNGKey(SEED))
    pa = actor.init(ka, spec)
    pc = critic.init(kc, d, c["hidden"], init=c["init"], out_scale=c["out_scale"])
    predict = actor.make(spec)[0]
    value = critic.make(activation=c["activation"])
    norm = init_norm(d)

    def policy(obs, goal, privileged):
        a = predict(pa, obs, goal)
        v = value(pc, normalize(norm, privileged, c["norm_eps"]))
        if a.shape != (BATCH, n) or v.shape != (BATCH,) or not np.isfinite(v).all() or not np.isfinite(a).all():
            raise ValueError("Actor or critic output")
        return np.asarray(a)

    def size(tree):
        return sum(int(x.size) for x in jax.tree.leaves(tree))

    return policy, dict(observation=d, action=n, actor_parameters=size(pa["net"]),
                        actor_normalizer=size(pa["obs_norm"]), critic_parameters=size(pc))


def plumbing(level, env):
    x = jnp.full((env.action_dim,), .2)
    q, v = (jnp.float32(level.reset()[k]) for k in ("q", "v"))

    def outputs(raw):
        bindings = commands(raw, env.active, jnp)
        return bindings, level.controls(q, v, bindings, jnp)

    bindings, forces = jax.jacfwd(outputs)(x)
    expected = np.zeros((6, env.action_dim))
    for i, b in enumerate(env.active):
        expected[b, i] = 1 if b < 4 else .5
    np.testing.assert_array_equal(bindings, expected)
    if not np.isfinite(forces).all():
        raise ValueError("Non-finite force Jacobian")
    _, negative = jax.jacfwd(outputs)(-x)
    if not np.isfinite(negative).all():
        raise ValueError("Non-finite reverse control Jacobian")
    return np.linalg.norm(np.asarray(forces), axis=0), np.linalg.norm(np.asarray(negative), axis=0)


def delayed(level, active, scene, action, missing):
    """Continue only flat reward probes past the learner's four-decision window."""
    if not missing:
        return {}, 0
    ids = [0]+[i for j in missing for i in (1+2*j, 2+2*j)]
    state = jax.device_get(scene)
    applied = commands(action, active)
    rows = {i:dict(level.reset(), **{k:np.asarray(getattr(state, k)[i]).tolist() for k in Physics._fields})
            for i in ids}
    first = {j:None for j in missing}
    count = 0
    for step in range(HORIZON+1, level.params["max_timesteps"]+1):
        rewards = {}
        for i in ids:
            current = rows[i]
            if current["event"] or current["truncated"]:
                rewards[i] = 0.
            else:
                rows[i] = level.step(current, applied[i])
                count += 1
                rewards[i] = rows[i]["reward"]
        for j in missing:
            if first[j] is None and max(abs(rewards[i]-rewards[0]) for i in (1+2*j, 2+2*j)) > EPS:
                first[j] = step
        if all(first.values()):
            break
    return first, count


def starts(level, env):
    train, test = velocities(level), velocities(level, evaluation=True)
    jac = anchor_constraints(level)
    all_v = np.concatenate([train, test])
    error = np.max(abs((all_v-test[0])@jac.T), initial=0.)
    if train.shape != (128, level.model.nv) or test.shape != (33, level.model.nv) or error > 1.e-10:
        raise ValueError("Reset layout or anchor velocity")
    np.testing.assert_array_equal(test[0], level.reset()["v"])
    train_set = {x.tobytes() for x in train.astype(np.float32)}
    shared = sum(v.tobytes() in train_set for v in test.astype(np.float32))

    sampled = env.batch_reset(jax.random.PRNGKey(SEED), BATCH)
    np.testing.assert_array_equal(sampled.scene.v, train[np.asarray(sampled.index)].astype(np.float32))
    if np.any(sampled.scene.step) or np.any(sampled.scene.event) or np.any(sampled.ep):
        raise ValueError("Reset enters a finished episode")
    np.testing.assert_allclose(sampled.residual, features(level, np.asarray(sampled.scene.q),
                                                        np.asarray(sampled.scene.v)), atol=2e-6)
    # Canonical probes 0..12, policy-controlled training variant 13, timeout
    # control 14 and physical scoring-overlap control 15.
    i, xy = overlap(level.scene)
    k = 3*level.slots[i]
    q = sampled.scene.q.at[15, k:k+2].set(xy)
    v = jnp.broadcast_to(jnp.float32(test[0]), sampled.scene.v.shape).at[13].set(sampled.scene.v[13])
    age = sampled.ep.at[14].set(env.limit-1)
    scene = sampled.scene._replace(q=q, v=v, step=age)
    state = sampled._replace(scene=scene, ep=age, residual=features(level, q, v, jnp))
    return state, dict(training=len(train), evaluation=len(test), shared_velocities=shared,
                       max_anchor_velocity_error=float(error), policy_row=int(sampled.index[13]))


def validate(level, env, prev, nxt, action):
    engine = env.engine
    applied = np.zeros((BATCH, 6))
    for i, b in enumerate(env.active):
        raw = np.clip(action[:, i], -1., 1.)
        applied[:, b] = raw if b < 4 else .5*(raw+1.)
    np.testing.assert_allclose(engine.controls, applied, atol=1e-7)
    live = np.asarray(~(env.terminated(prev) | env.truncated(prev)))
    reward, terms = jax.vmap(env.reward)(prev, nxt, jnp.asarray(action))
    if set(terms) != {"native"}:
        raise ValueError("Unexpected objective")
    np.testing.assert_array_equal(terms["native"], reward)
    for k, observed in zip(Physics._fields, nxt.scene, strict=True):
        value = np.asarray([r[k] for r in engine.rows], dtype=observed.dtype)
        value[~live] = np.asarray(getattr(prev.scene, k))[~live]
        np.testing.assert_array_equal(observed, value)
    expected = np.array([r["reward"] for r in engine.rows], np.float32)
    np.testing.assert_array_equal(reward, np.where(live, expected, 0.))
    np.testing.assert_array_equal(nxt.ep, nxt.scene.step)
    for check, flag in ((env.terminated, "terminated"), (env.truncated, "truncated")):
        np.testing.assert_array_equal(np.asarray(check(nxt))[live],
                                      np.asarray([r[flag] for r in engine.rows])[live])
    reference = features(level, np.asarray(nxt.scene.q), np.asarray(nxt.scene.v))
    np.testing.assert_allclose(nxt.residual, reference, atol=2e-6)
    restored = env.restore(env.compact(nxt))
    for old, new in zip(jax.tree.leaves(nxt), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(old, new)
    return np.asarray(reward)


def audit(name):
    level = Level(name)
    info = read("reports/families.json")["levels"][name]
    engine = CpuStep(level)
    env = FamilyControl(engine, level)
    if (env.active != info["active"] or digest(level.xml) != info["xml_sha256"]
            or digest(level.scene) != info["scene_sha256"]):
        raise ValueError("Packaged model or bindings mismatch")
    d = 4*len(level.goal_pairs)+5*len(level.moving)
    if env.obs.hist_dim != d or env.obs.critic_dim != d or env.obs.goal_dim or env.action_dim != len(env.active):
        raise ValueError("Unexpected feature dimensions")
    state, reset = starts(level, env)
    model, dims = networks(d, env.action_dim)
    forward, reverse = plumbing(level, env)
    action = np.zeros((BATCH, env.action_dim), np.float32)
    for j in range(env.action_dim):
        action[1+2*j:3+2*j, j] = [-.8, .8]
    action[12] = 1.2  # clip at the binding boundary
    outputs, rewards, policy = [], [], []
    for t in range(HORIZON):
        obs, goal = jax.vmap(env.policy_obs)(state)
        priv = jax.vmap(env.critic_obs)(state)
        np.testing.assert_array_equal(obs, priv)
        action[13] = model(obs, goal, priv)[13]
        after = env.batch_step(state, jnp.asarray(action))
        reward = validate(level, env, state, after, action)
        if t == 0:
            if not env.truncated(after)[14] or not env.terminated(after)[15]:
                raise ValueError("Missing timeout or scoring-contact control")
            forced = int(after.scene.event[15])
        if t and (reward[14] != 0. or reward[15] != 0.):
            raise ValueError("Finished trajectory produced reward")
        rewards.append(reward)
        outputs.append(np.asarray(after.residual))
        policy.append(dict(action=action[13].tolist(), command=engine.controls[13].tolist(),
                           native=float(reward[13]), event=int(after.scene.event[13])))
        state = env.restore(env.compact(after))

    def contrasts(trace, i):
        diff = np.asarray(trace)[:, 1+2*i:3+2*i]-np.asarray(trace)[:, :1]
        return np.max(abs(diff).reshape(HORIZON, -1), axis=-1)

    controls = {}
    for i, binding in enumerate(env.active):
        obs, score = contrasts(outputs, i), contrasts(rewards, i)
        controls[str(binding)] = dict(force_jacobian_l2=float(forward[i]),
                                      negative_force_jacobian_l2=float(reverse[i]),
                                      observation_max=float(obs.max()), native_reward_max=float(score.max()),
                                      first_native_reward=float(score[0]),
                                      first_observed_reward_decision=next((t+1 for t,s in enumerate(score) if s>EPS), None))
    missing = [i for i,b in enumerate(env.active) if controls[str(b)]["native_reward_max"] <= EPS]
    later, count = delayed(level, env.active, state.scene, action, missing)
    for i, step in later.items():
        controls[str(env.active[i])]["first_observed_reward_decision"] = step
    return dict(compatible=True, dimensions=dims, reset=reset, active=env.active, controls=controls,
                goal_pairs=len(level.goal_pairs), moving_bodies=len(level.moving),
                dense_reward_scale=level.params["dense_reward_scale"], forced_event=forced, timeout=env.limit,
                live_steps=engine.count, followup_steps=count, policy_trace=policy)


def summarize(rows):
    controls = [(n, k, c) for n, row in rows.items() for k, c in row.get("controls", {}).items()]
    return dict(total=len(rows), compatible=sum(r["compatible"] for r in rows.values()),
                live_steps=sum(r.get("live_steps", 0) for r in rows.values()),
                followup_steps=sum(r.get("followup_steps", 0) for r in rows.values()),
                active_bindings=len(controls),
                zero_positive_force_jacobian=[[n,k] for n,k,c in controls if c["force_jacobian_l2"] <= EPS],
                zero_negative_force_jacobian=[[n,k] for n,k,c in controls if c["negative_force_jacobian_l2"] <= EPS],
                no_observation_contrast=[[n,k] for n,k,c in controls if c["observation_max"] <= EPS],
                no_window_reward_contrast=[[n,k] for n,k,c in controls if c["native_reward_max"] <= EPS],
                no_episode_reward_contrast=[[n,k] for n,k,c in controls if c["first_observed_reward_decision"] is None],
                no_reward_contrast_levels=[n for n,r in rows.items() if r["compatible"] and
                                           all(c["native_reward_max"] <= EPS for c in r["controls"].values())],
                first_reward_contrast=sum(c["first_native_reward"] > EPS for _,_,c in controls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/family-adapter.json"))
    args = parser.parse_args()
    rows = {}
    for name in read("locks/inventory.json")["kinetix"]:
        try:
            rows[name] = audit(name)
        except Exception as exc:
            rows[name] = dict(compatible=False, error=repr(exc))
            print("FAILED", name, exc, flush=True)
        if len(rows) % 10 == 0:
            print(len(rows), "levels", flush=True)
    result = dict(backend=CpuStep.backend, objective="kinetix_native", window=HORIZON, seed=SEED, tolerance=EPS,
                  config_sha256=sha("configs/small.toml"), summary=summarize(rows), levels=rows,
                  limits=["Force Jacobians stop at generalized actuator forces. No physical gradient or training claim.",
                          "Reward contrasts compare four real transitions with fixed actions from canonical reset.",
                          "Flat probes continue on scalar Level.step to first contrast or episode end with post-event reward masked.",
                          "No contrast in this short window does not imply an uncontrollable level."])
    write(args.out, result)
    print({k:len(v) if isinstance(v,list) else v for k,v in result["summary"].items()})
    if result["summary"]["compatible"] != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
