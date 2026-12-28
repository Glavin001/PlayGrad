"""Audit frozen native h4 action cotangents using upstream NablaPO windows.

CPU mode evaluates centered differences through Level.step. Only CUDA mode
computes physics VJPs. Neither mode performs an update or changes a checkpoint.
"""

import argparse
from collections import namedtuple
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.config import resolve
from nablapo.core import checkpoint
from nablapo.core.critic import init_norm
from nablapo.core.trainer import actor_spec_for, jax_setup
from nablapo.core.tree import tree_where
from nablapo.core.windows import make_window
from nablapo.nets import actor, critic
from nablapo.tasks import registry

from playgrad.engine import Engine, State, batch_reset, load_case
from playgrad.files import read, sha, write
from playgrad.gpu_task import ThrustControl, ThrustTask, features, load_variants
from playgrad.levels import Level

RUN = Path("reports/modal/native-nablapo-001/task")
N, H = 32, 8
SCALES = (0.01, 0.003, 0.001)
SIZE = 0.08
# Four phases of eight independent, generated development gaps, all pre-impact.
AGES = np.repeat(np.int32([0, 8, 16, 22]), 8)
GAPS = np.tile(np.random.default_rng(883240).uniform(0.55, 1.55, 8).astype(np.float32), 4)
PREFIX_SEED, WINDOW_SEED, TAIL_SEED, RANDOM_SEED, RESET_SEED = (
    883251,
    883252,
    883253,
    883254,
    883255,
)
Traced = namedtuple("Traced", (*State._fields, "contact"))


def traced(s):
    return Traced(*s, jnp.zeros((s.step.size, 2), jnp.int32))


class Control(ThrustControl):
    def reward(self, prev, state, action):
        r, terms = super().reward(prev, state, action)
        return r, {**terms, "contact": state.scene.contact}


class Device:
    def __init__(self, model, scene, reset):
        self.scene = scene
        self.engine = Engine(model, scene, reset)
        if model.npair > 30:
            raise ValueError("h4 contact mask exceeds capacity")

    def step(self, s, action):
        nxt, (_, _, pair, dist) = self.engine.trace_step(s, action)
        return Traced(*nxt, contact_mask(pair, dist))


def contact_mask(pair, dist):
    bits = jnp.where((pair >= 0) & (dist <= 0), 1 << jnp.maximum(pair, 0), 0)
    return jnp.bitwise_or.reduce(bits.astype(jnp.int32), axis=-1)


class CPU:
    """A host callback to the real local MuJoCo level. No surrogate reverse rule."""

    def __init__(self, model, scene, reset):
        self.scene = scene
        self.level = Level("s/h4_thrust_aim", scene=scene)
        ids = self.level.shape_ids
        self.bits = {
            tuple(sorted((ids[i], ids[j]))): 1 << k
            for k, (i, j) in enumerate(zip(model.pair_geom1, model.pair_geom2, strict=True))
        }

    def simulate(self, s, actions):
        nxt = []
        for i, act in enumerate(np.asarray(actions)):
            state = {k: np.asarray(v)[i] for k, v in zip(s._fields, s, strict=True)}
            trace = []

            def record(q, v, contacts, trace=trace):
                trace.append(sum({self.bits[tuple(sorted(p))] for p in contacts}))

            row = self.level.step(
                dict(state, terminated=False, truncated=False), act, on_substep=record
            )
            nxt.append(dict(row, contact=trace))
        return Traced(
            *(np.asarray([r[k] for r in nxt], v.dtype) for k, v in zip(s._fields, s, strict=True))
        )

    def step(self, s, action):
        spec = jax.tree.map(lambda a: jax.ShapeDtypeStruct(a.shape, a.dtype), s)
        return jax.pure_callback(self.simulate, spec, s, action)


def restore(path, spec, cfg):
    arrays, meta = checkpoint.read(path)
    if path.name != f"full_{int(meta['update']):06d}.npz":
        raise ValueError("checkpoint update mismatch")
    key = jax.random.PRNGKey(0)
    c = cfg.critic
    trees = (
        actor.init(key, spec),
        critic.init(key, 4, c.hidden, c.init, c.norm, c.out_scale),
        init_norm(4),
    )
    values = tuple(
        checkpoint.restore(arrays, name, tree)
        for name, tree in zip(("actor", "critic", "cnorm"), trees, strict=True)
    )
    if not all(np.isfinite(x).all() for x in jax.tree.leaves(values)):
        raise ValueError("non-finite checkpoint")
    return jax.device_put(values)


def config(run):
    if ThrustTask.name not in registry.names():
        registry.register(ThrustTask.name, ThrustTask)
    cfg = resolve(run / "config.resolved.toml").config
    l = cfg.learner
    w = l.window
    if (
        cfg.task.family != ThrustTask.name
        or cfg.task.env != "thrust"
        or l.num_envs != N
        or w.horizon != H
        or w.act_noise != 0.09
        or w.max_episode_steps != 256
        or w.mask_after_done
        or w.truncation_value != "next"
        or w.restart_value
        or w.term_penalty
        or w.fail_penalty
        or l.critic.value_bound
        or not l.targets.enabled
        or l.gamma != 0.99
        or w.cot_clip != 3.0
    ):
        raise ValueError("unexpected training objective")
    return cfg


def observations(env, cfg, spec):
    """Construct immutable on-policy snapshots and the actual stochastic input tape."""
    policy = actor.make(spec)[0]
    seed = jax.random.PRNGKey
    ages = jnp.asarray(AGES)
    prefix = jax.random.normal(seed(PREFIX_SEED), (int(AGES.max()), N, 1))
    noise = jax.vmap(lambda k: jax.random.normal(jax.random.fold_in(k, 7), (N, 1)))(
        jax.random.split(seed(WINDOW_SEED), H)
    )
    initial = env.batch_reset(seed(RESET_SEED), N)
    scene = traced(batch_reset(env.engine.scene_reset, N))
    scene = scene._replace(q=scene.q.at[:, 6].set(scene.q[:, 0] - jnp.asarray(GAPS)))
    initial = initial._replace(
        scene=scene, index=jnp.arange(N), residual=features(scene.q, scene.v)
    )

    @jax.jit
    def start(actor_params):
        def step(t, s):
            raw = (
                policy(actor_params, s.residual, jnp.empty((N, 0)))
                + cfg.window.act_noise * prefix[t]
            )
            return tree_where(t < ages, env.batch_step(s, raw), s)

        return jax.lax.fori_loop(0, len(prefix), step, initial)

    return start, initial, prefix[:, :, 0], noise[:, :, 0]


def window_fn(env, cfg, spec, clip):
    c = cfg.critic
    V = critic.make(cfg.actor.precision, c.activation, c.norm)

    # The switch zeros only the value readout. It leaves the actor, critic
    # normalization, physical actions, episode resets and all noise untouched.
    def value(params, x):
        weights, scale = params
        return scale * V(weights, x)

    window = make_window(
        env,
        replace(cfg.window, cot_clip=clip),
        cfg.gamma,
        actor.make(spec),
        value,
        eps=c.norm_eps,
        record_obs=True,
        record_pre=True,
    )

    def objective(params, start, reset, scale, delta, probe):
        a, v, norm = params
        loss, (_, log) = window(
            a,
            (v, scale),
            norm,
            start,
            reset,
            jax.random.PRNGKey(WINDOW_SEED),
            env.tables(),
            probe,
            delta[..., None],
        )
        return -loss, log

    return objective


def components(log, gamma=0.99):
    """Reconstruct each lane's reward and bootstrap sums from detached logs."""
    r, done, term, v = [np.asarray(log[k]) for k in ("r", "done", "term", "v2")]
    weight = np.ones(r.shape[1])
    out = np.zeros((2, r.shape[1]))
    for t in range(len(r)):
        out[0] += weight * r[t]
        weight *= gamma
        out[1] += weight * v[t] * (~term[t] & (done[t] | (t == len(r) - 1)))
        weight = np.where(done[t], 1.0, weight)
    return np.concatenate((out, out.sum(0, keepdims=True)))


def signature(log):
    terms = log["terms"]
    raw = np.asarray(terms["raw"])
    return np.concatenate(
        (
            terms["contact"],
            np.stack(
                [
                    terms["event"],
                    log["done"],
                    log["term"],
                    (raw >= 1).astype(int) - (raw <= -1).astype(int),
                ],
                axis=-1,
            ),
        ),
        axis=-1,
    ).astype(np.int32)


def interventions(grads, mask, train=None):
    """Equal Euclidean offsets in raw active control units, stopped at first reset."""

    def normalize(x):
        x = np.where(mask, x, 0.0)
        scale = np.linalg.norm(x, axis=0, keepdims=True)
        return (SIZE * x / np.where(scale > 0, scale, 1.0)).astype(np.float32)

    predicted = normalize(grads[2])
    random = normalize(np.random.default_rng(RANDOM_SEED).normal(size=mask.shape))
    random[:, ~np.any(predicted, axis=0)] = 0.0
    result = {
        "base": np.zeros_like(predicted),
        "predicted": predicted,
        "opposite": -predicted,
        "random": random,
        "reward": normalize(grads[0]),
        "critic": normalize(grads[1]),
    }
    if train is not None:
        result["cot_clipped"] = normalize(train)
    return result


def common_noise(prefix, window):
    noise = np.random.default_rng(TAIL_SEED).standard_normal((N, 256)).astype(np.float32)
    noise[:, :H] = np.asarray(window).T
    return {"ages": AGES, "gaps": GAPS, "prefix": np.asarray(prefix).T, "noise": noise}


def backward(env, cfg, spec, objective):
    raw = jax.jit(jax.grad(objective, argnums=4, has_aux=True))
    clipped = jax.jit(
        jax.grad(window_fn(env, cfg, spec, cfg.window.cot_clip), argnums=(4, 5), has_aux=True)
    )

    def evaluate(params, start, reset, zero, probe):
        def gradient(scale):
            g, _ = raw(params, start, reset, jnp.float32(scale), zero, probe)
            return np.asarray(g) * N

        total = gradient(1.0)
        r = gradient(0.0)
        (train, stats), training_log = clipped(params, start, reset, jnp.float32(1), zero, probe)
        (train_r, stats_r), _ = clipped(params, start, reset, jnp.float32(0), zero, probe)
        return {
            "ad": np.stack([r, total - r, total]),
            "cot_clipped": N * np.asarray(train),
            "cot_reward": N * np.asarray(train_r),
            # A float32 file round-trips the exact bfloat16 history without
            # requiring an external dtype extension when reopening the npz.
            "hist": np.asarray(training_log["hist"], dtype=np.float32),
            "training_actor": np.asarray(training_log["a_pi"])[..., 0],
            "training_signature": signature(jax.device_get(training_log)),
            "clip_stats_reward": np.asarray(stats_r) / H,
            "clip_stats": np.asarray(stats) / H,
        }

    return evaluate


def prepare(run, cuda, precision="training", snapshots=None):
    cfg = config(run)
    root = Path(cfg.task.fixtures)
    model, scene, initial = load_case(root)
    engine = (Device if cuda else CPU)(model, scene, initial)
    engine.scene_reset = initial
    variants = traced(load_variants(root, sha(root / "h4.xml")))
    env = Control(engine, variants)
    env.record_decisions = True
    spec = actor_spec_for(env, cfg, "mlp")
    saved = read(run / "policy_spec.json")["network"]
    if actor.ActorSpec(**{**saved, "hidden": tuple(saved["hidden"])}) != spec:
        raise ValueError("actor specification differs from training")
    cfg = cfg.learner
    start_fn, _, prefix, noise = observations(env, cfg, spec)
    reset = env.batch_reset(jax.random.PRNGKey(RESET_SEED), N)
    if precision != "training":
        if snapshots is None or precision not in ("critic", "both"):
            raise ValueError("Precision diagnostics require frozen starting states")
        # window_fn builds the critic from cfg.actor.precision and the policy from spec.
        cfg = replace(cfg, actor=replace(cfg.actor, precision="fp32"))
        if precision == "both":
            spec = replace(spec, precision="fp32")
    objective = window_fn(env, cfg, spec, 0.0)
    forward = jax.jit(objective)
    if cuda:
        reverse = backward(env, cfg, spec, objective)

    def audit(path):
        params = restore(path, spec, cfg)
        if snapshots is None:
            start = start_fn(params[0])
        else:
            name = path.name.replace("full_", "direction_")
            with np.load(snapshots/name) as tape:
                if str(tape["checkpoint_sha256"]) != sha(path):
                    raise ValueError("Starting states belong to different weights")
                scene = Traced(*(jnp.asarray(tape["state_"+k]) for k in Traced._fields))
                start = reset._replace(scene=scene, ep=scene.step, index=jnp.arange(N),
                                       residual=features(scene.q,scene.v))
                np.testing.assert_array_equal(start.residual,tape["start"])
                np.testing.assert_array_equal(reset.index,tape["reset"])
        if np.any(start.scene.event) or not np.array_equal(start.scene.step, AGES):
            raise ValueError("prefix crossed a terminal boundary")
        probe = jnp.zeros(2)
        zero = np.zeros((H, N), np.float32)
        scalars = []

        def evaluate(delta):
            scalar, logs = jax.device_get(
                forward(params, start, reset, jnp.float32(1), delta, probe)
            )
            scalars.append(scalar)
            values = components(logs)
            np.testing.assert_allclose(values[2].mean(), scalar, atol=2e-6, rtol=1e-5)
            return logs, values

        logs, values = evaluate(zero)
        mode = signature(logs)
        result = common_noise(prefix, noise)
        result.update(
            start=np.asarray(start.residual),
            reset=np.asarray(reset.index),
            base=values,
            signature=mode,
            checkpoint_sha256=sha(path),
            method="cuda_vjp" if cuda else "mujoco_fd",
            **{"state_" + k: np.asarray(v) for k, v in start.scene._asdict().items()},
            obs=logs["cobs"],
            reward=logs["r"],
            v2=logs["v2"],
            raw=logs["terms"]["raw"],
            age=logs["terms"]["age"],
            actor=logs["a_pi"][..., 0],
        )
        np.testing.assert_allclose(
            result["actor"] + 0.09 * result["noise"][:, :H].T, result["raw"], atol=2e-6
        )
        if cuda:
            result.update(reverse(params, start, reset, zero, probe))
        else:
            result["hist"] = np.asarray(logs["hist"], dtype=np.float32)
            result["training_actor"] = result["actor"]
        probes = []
        modes = []
        for h in SCALES:
            pairs = []
            branches = []
            for t in range(H):
                delta = zero.copy()
                delta[t] = h
                pos, p = evaluate(delta)
                neg, m = evaluate(-delta)
                pairs.append((p - m) / (2 * h))
                branches.append(np.stack([signature(pos), signature(neg)]))
            probes.append(np.stack(pairs, axis=1))
            modes.append(np.stack(branches))
        result["fd"] = np.stack(probes)
        raw_values = np.asarray(scalars[1:]).reshape(len(SCALES), H, 2)
        result["scalar_pairs"] = raw_values
        result["scalar_fd"] = (raw_values[:, :, 0] - raw_values[:, :, 1]) / (
            2 * np.asarray(SCALES)[:, None]
        )
        result["mode_pairs"] = np.stack(modes)
        result["mask"] = (np.cumsum(logs["done"], axis=0) - logs["done"] == 0) & (
            np.abs(result["raw"]) < 1
        )
        directions = interventions(
            result.get("ad", result["fd"][0]), result["mask"], result.get("cot_clipped")
        )
        for name, offset in directions.items():
            _, val = evaluate(offset)
            result["delta_" + name] = offset
            result["objective_" + name] = val
        return result

    return audit


def stability(data):
    """A reference must agree at adjacent scales before inspecting autodiff."""
    # (scale, input t, sign, output t, lane, branch)
    diff = data["mode_pairs"] != data["signature"][None, None, None, ...]
    changed = diff.any(axis=(2, 3))
    same = ~changed.any(axis=-1)
    fd = data["fd"]
    close = np.abs(fd[:-1] - fd[1:]) <= 0.001 + 0.05 * np.abs(fd[:-1])
    stable = close & same[:-1, None] & same[1:, None]
    reference = np.where(stable[0], fd[0], fd[1])
    return reference, stable.any(axis=0), changed


def quality(g, fd, stable):
    err = np.abs(g - fd)
    selected = stable & (np.abs(fd) > 0.01)
    return {
        "stable": int(stable.sum()),
        "within_tol": int(np.sum(stable & (err <= 0.001 + 0.05 * np.abs(fd)))),
        "abs_error_p95": float(np.quantile(err[stable], 0.95)) if stable.any() else None,
        "sign_tested": int(selected.sum()),
        "sign_agree": int(np.sum(selected & (g * fd > 0))),
        "nonzero": int(np.count_nonzero(g)),
    }


def summary(data):
    reference, stable, changed = stability(data)
    names = ("reward", "critic", "full")
    gpu = "ad" in data
    g = data.get("ad", data["fd"][0])
    mask = data["mask"]

    def norm(x):
        return float(np.linalg.norm(x[mask]))

    def quality_report(keep):
        return {name: quality(g[i], reference[i], stable[i] & keep) for i, name in enumerate(names)}

    report = {
        "method": str(data["method"]),
        "num_envs": N,
        "horizon": H,
        "scales": SCALES,
        "fixed_intervention_l2": SIZE,
        "components_mean": dict(zip(names, data["base"].mean(axis=1).tolist(), strict=True)),
        "active_l2": dict(zip(names, map(norm, g), strict=True)),
        "cosine_reward_critic": float(
            np.sum(g[0][mask] * g[1][mask]) / max(1e-30, norm(g[0]) * norm(g[1]))
        ),
        "critic_reverses_reward": int(np.sum(mask & (g[0] * g[2] < 0))),
        "active": int(mask.sum()),
        "saturated": int(np.sum(abs(data["raw"]) >= 1)),
        "within_window_ends": int(data["signature"][..., 3].sum()),
        "live_stable": dict(zip(names, [int(np.sum(s & mask)) for s in stable], strict=True)),
        "switches_per_scale": {
            key: changed[..., sl].any(-1).sum((1, 2)).tolist()
            for key, sl in (
                ("contact", slice(2)),
                ("end_or_event", slice(2, 5)),
                ("clamp", slice(5, 6)),
            )
        },
        "max_scalar_reconstruction_fd_error": float(
            np.max(abs(data["scalar_fd"] - data["fd"][:, 2].mean(-1)))
        ),
        "window_arms": {},
    }
    if gpu:
        # Incoming persistent resting contacts are counted. New / disappearing
        # contacts are distinguished from mode changes under perturbation.
        contacts = np.any(data["signature"][:, :, :2], axis=(0, 2))
        report.update(
            training_actor_drift=float(np.max(np.abs(data["training_actor"] - data["actor"]))),
            training_signature_mismatches=int(
                np.sum(np.any(data["training_signature"] != data["signature"], axis=-1))
            ),
            ad_vs_fd=quality_report(np.ones_like(mask)),
            active_ad_vs_fd=quality_report(mask),
            contact_ad_vs_fd=quality_report(mask & contacts),
            no_contact_ad_vs_fd=quality_report(mask & ~contacts),
            clip_stats=data["clip_stats"].tolist(),
            cot_clipped_l2=norm(data["cot_clipped"]),
            cot_sign_changes=int(np.sum(mask & (g[2] * data["cot_clipped"] < 0))),
            scalar_ad_vs_fd=(g[2].mean(1)[None, :] - data["scalar_fd"]).tolist(),
        )
    for k, v in data.items():
        if k.startswith("objective_"):
            change = v[2] - data["base"][2]
            report["window_arms"][k.removeprefix("objective_")] = {
                "mean_change": float(np.mean(change)),
                "better": int(np.sum(change > 1e-6)),
                "equal_within_1e_6": int(np.sum(abs(change) <= 1e-6)),
                "worse": int(np.sum(change < -1e-6)),
            }
    return report


def run(args):
    jax_setup()
    if args.cuda:
        from nablaengine import jax_ffi
    elif jax.default_backend() != "cpu":
        raise RuntimeError("CPU mode requires JAX_PLATFORMS=cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    audit = prepare(args.run, args.cuda, args.precision, args.snapshots)
    if args.cuda:
        jax_ffi.read_diagnostics(reset=True)
    for update in args.updates:
        src = args.run / f"ckpt/full_{update:06d}.npz"
        data = audit(src)
        path = args.out / f"direction_{update:06d}.npz"
        np.savez_compressed(path, **data)
        if not all(np.isfinite(x).all() for x in data.values() if np.asarray(x).dtype.kind == "f"):
            raise FloatingPointError(f"nonfinite audit, saved {path}")
        report = summary(data)
        report.update(update=update, checkpoint_sha256=sha(src), trace_sha256=sha(path),
                      precision=args.precision)
        if args.snapshots is not None:
            report["snapshot_sha256"] = sha(args.snapshots/path.name)
        if args.cuda:
            report["diagnostics"] = jax_ffi.read_diagnostics(reset=True)
        write(path.with_suffix(".json"), report)
        print(
            update,
            report["method"],
            report["active_l2"],
            report["window_arms"]["predicted"],
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--cpu", action="store_true")
    backend.add_argument("--cuda", action="store_true")
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--precision",choices=("training","critic","both"),default="training")
    parser.add_argument("--snapshots",type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, nargs="+", default=[256])
    run(parser.parse_args())
