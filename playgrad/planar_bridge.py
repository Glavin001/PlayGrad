"""NablaPO bench interface to the coupled planar Kinetix plant.

The production backend delegates every free substep and its VJP to NablaEngine.
PlanarEngine carries the joint and contact caches over both substeps and decisions.
The CPU path is a separately requested diagnostic, never a fallback.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import jax
import jax.numpy as jnp
import nablaengine
import numpy as np
from nablapo.config import resolve
from nablapo.config.schema import opt
from nablapo.tasks import registry
from nablapo.tasks.api import Built, SamplerSpace
from nablapo.tasks.bench.config import BenchConfig
from nablapo.tasks.bench.task import BenchTask

from playgrad.families import STEPS, inputs
from playgrad.official_bridge_task import CanonicalEnv, Plant
from playgrad.planar import PlanarLevel
from playgrad.planar_engine import PlanarEngine
from scripts.official_nabla import CONFIG, ROOT, recipe, require

FAMILY = "playgrad_kinetix_planar"
SCENES = ("s/h2_one_wheel_car", "m/arm_left")


@dataclass(frozen=True)
class PlanarConfig(BenchConfig):
    family: str = opt(
        FAMILY,
        "Kinetix via NablaEngine free motion and planar constraints",
        choices=("bench", FAMILY),
    )


class PlanarTask(BenchTask):
    name = FAMILY
    Config = PlanarConfig

    @cached_property
    def physics(self):
        c = self.cfg
        require(
            c.family == FAMILY
            and c.env in SCENES
            and not (c.integrator or c.refine or c.iterations),
            "unexpected scene or simulator override",
        )
        require(nablaengine.__version__ == "1.0.5", "expected benchmark engine")
        return PlanarEngine(PlanarLevel(c.env))

    def make_task(self):
        return Plant(engine=self.physics)

    def make_env(self, lib=None, eval_mode=False):
        return CanonicalEnv(self.make_task(), self.cfg)

    def build(self, ctx):
        env = self.make_env()
        info = self.physics.info
        record = {
            "physics": {
                "backend": self.physics.backend,
                "engine": info["engine"],
                "version": nablaengine.__version__,
                "key": info["key"],
                "built": info["built"],
            },
            "env": self.cfg.env,
            "obs_dim": env.obs_dim,
            "action_dim": env.nu,
            "observation": "symbolic_flat",
            "actions": "continuous",
            "live_state": True,
        }
        return Built(env, SamplerSpace("env", 0), record, tuple(ctx["batch_sizes"]))


def overrides(name):
    require(name in SCENES, "expected the archived wheel or arm")
    return [f"task.family={FAMILY}", f'task.env="{name}"']


def resolved_planar(name, root=ROOT):
    base, protocol = recipe("cheetah-run", root)
    if FAMILY not in registry.names():
        registry.register(FAMILY, PlanarTask)
    require(registry.get(FAMILY) is PlanarTask, "task registration collision")
    result = resolve(Path(root) / CONFIG, overrides(name))
    require(
        base.values.keys() == result.values.keys()
        and {k for k in base.values if base.values[k] != result.values[k]}
        == {"task.family", "task.env"}
        and result.config.learner == base.config.learner,
        "unexpected learner or runtime override",
    )
    return result, protocol


def build(name, *, cpu=False, root=ROOT):
    cfg = resolved_planar(name, root)[0].config.task
    if not cpu:
        return PlanarTask(cfg).make_env()
    require(jax.default_backend() == "cpu", "CPU diagnostic requested on a different backend")
    from scripts.planar_probe import diagnostic

    return CanonicalEnv(Plant(engine=diagnostic(PlanarLevel(name))), cfg)


def _reverse(plant, actions, direction):
    # One scan body and one compiled pullback shared by both objective seeds.
    # Deployment policy commands have already been mapped to control range.
    # BenchEnv.applied would additionally shrink the endpoints to +/-0.9999.
    start = plant.reset(jax.random.PRNGKey(0), len(actions))

    def tick(ts, u):
        after = plant.step(ts, u)
        return after, after.qvel

    def objective(u, weight):
        state, v = jax.lax.scan(tick, start, u.swapaxes(0, 1))
        y = jnp.stack((v[0] @ direction, state.aux["scene"]["score"]))
        return jnp.sum(y * weight[:, None]), y

    run = jax.jit(jax.value_and_grad(objective, has_aux=True))
    (_, values), velocity = run(actions, jnp.float32([1, 0]))
    (_, _), score = run(actions, jnp.float32([0, 1]))
    return np.asarray(values), np.stack((velocity, score))


def _forward(engine, direction):
    """Direct physical trace, including every substep and the first terminal decision."""
    planar = hasattr(engine.level, "pairs")

    def tick(state, u):
        live = (state.event == 0) & (state.step < engine.level.params["max_timesteps"])
        after, tape = engine.trace_step(state, u)
        if planar:
            signature = tape
        else:
            _, _, pair, dist = tape
            signature = jnp.sort(jnp.where((pair >= 0) & (dist <= 0), pair, -1), axis=-1)
        signature = jnp.where(live[:, None, None], signature, 0)
        after = jax.tree.map(
            lambda x, y: jnp.where(live.reshape((-1,) + (1,) * (x.ndim - 1)), x, y), after, state
        )
        finite = jnp.stack(
            [jnp.all(jnp.isfinite(x.reshape(len(u), -1)), axis=1) for x in after]
        ).all(0)
        return after, (after.v, signature, after.event, live, finite)

    def simulate(u):
        last, (v, contacts, events, live, finite) = jax.lax.scan(
            tick, engine.reset(len(u)), u.swapaxes(0, 1)
        )
        return jnp.stack((v[0] @ direction, last.score)), contacts, events, live, finite.all(0)

    run = jax.jit(simulate)

    def evaluate(u):
        return jax.device_get(run(jnp.asarray(u)))

    return evaluate


def gradients(engine, actions):
    """Compare Plant VJPs with centered direct engine probes of decision-zero controls.

    Commands are the normalized, already applied continuous inputs to Kinetix.
    Preserve clipping in Level.controls. The diagnostic native sum uses no critic,
    discount, action surrogate or policy feedback. Samples are ordered as supplied.
    """
    actions = np.asarray(actions, dtype=np.float32)
    require(
        actions.ndim == 3
        and actions.shape[1:] == (8, 6)
        and len(actions) > 0
        and np.isfinite(actions).all()
        and (np.abs(actions) <= 1).all(),
        "expected finite normalized [batch,8,6] commands",
    )
    plant = Plant(engine=engine)
    level = engine.level
    active = inputs(level)[0]
    inactive = sorted(set(range(6)) - set(active))
    require(active and inactive, "expected at least one active and one disconnected binding")
    direction = jnp.asarray(np.random.default_rng(613).normal(size=level.model.nv), jnp.float32)
    primal, reverse = _reverse(plant, jnp.asarray(actions), direction)
    evaluate = _forward(engine, direction)
    base, contacts, events, live, finite = evaluate(actions)
    objectives = ("velocity", "score")

    def scalar(x):
        return float(x) if np.isfinite(x) else None

    rows = []
    for channel in [*active, inactive[0]]:
        for eps in STEPS:
            offset = np.zeros_like(actions)
            offset[:, 0, channel] = eps
            plus, cp, ep, lp, fp = evaluate(actions + offset)
            minus, cm, em, lm, fm = evaluate(actions - offset)
            dc = np.logical_or(cp != contacts, cm != contacts).any(axis=-1)
            de = (ep != events) | (em != events) | (lp != live) | (lm != live)
            for lane in range(len(actions)):
                value = float(actions[lane, 0, channel])
                lo, hi = value - eps, value + eps
                row = {
                    "lane": lane,
                    "binding": channel,
                    "epsilon": eps,
                    "active": channel in active,
                    "command": value,
                    "crosses_control_clamp": channel in active
                    and (hi >= 1 or lo <= (-1 if channel < 4 else 0) <= hi),
                    "crosses_motor_zero": channel in active and channel < 4 and lo <= 0 <= hi,
                    "finite_states": bool(finite[lane] and fp[lane] and fm[lane]),
                    "contact_switches": np.flatnonzero(dc[:, lane].ravel()).tolist(),
                    "event_or_mask_switches": np.flatnonzero(de[:, lane]).tolist(),
                }
                for i, key in enumerate(objectives):
                    fd = (float(plus[i, lane]) - float(minus[i, lane])) / (2 * eps)
                    grad = float(reverse[i, lane, 0, channel])
                    row[key] = {
                        "centered": scalar(fd),
                        "reverse": scalar(grad),
                        "absolute_error": scalar(abs(grad - fd)),
                    }
                rows.append(row)
    return {
        "level": level.level_id,
        "backend": getattr(engine, "backend", "cpu_free_step_numerical_diagnostic"),
        "batch": len(actions),
        "horizon": 8,
        "active": active,
        "disconnected": inactive,
        "epsilon": list(STEPS),
        "finite": bool(
            np.isfinite(reverse).all()
            and np.isfinite(primal).all()
            and all(r["finite_states"] for r in rows)
        ),
        "disconnected_peak": scalar(np.max(np.abs(reverse[:, :, :, inactive]))),
        "base": {key: [scalar(x) for x in base[i]] for i, key in enumerate(objectives)},
        "base_max_difference": {
            key: scalar(abs(base[i] - primal[i]).max()) for i, key in enumerate(objectives)
        },
        "gradient_norms": {
            key: [scalar(x) for x in np.linalg.norm(reverse[i], axis=(1, 2))]
            for i, key in enumerate(objectives)
        },
        "score_vjp": [[[scalar(x) for x in step] for step in lane] for lane in reverse[1]],
        "events": events.T.tolist(),
        "live_decisions": live.sum(axis=0).tolist(),
        "projection": np.asarray(direction).tolist(),
        "protocol": "First command only. Velocity after decision one projected with seed 613. Score sums eight native rewards. "
        "Contact switches are zero-based substeps (planar manifold slots or sorted stock pair IDs with multiplicity). "
        "Event or mask switches are zero-based decisions. Unchanged contacts do not exclude joint, friction or clamp changes.",
        "rows": rows,
    }
