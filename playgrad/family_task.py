"""A per-model continuous NablaPO adapter for verified Kinetix packages.

The actor reads relative goal position/velocity, body angles and velocities.
Only bound controls enter the network. The default training reward and hard contacts come from the physical step.
The earlier progress surrogate remains available for diagnostic comparisons.
"""

from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from nablapo.config.schema import opt
from nablapo.core.tree import tree_where
from nablapo.tasks.api import Built, ObsLayout, SamplerSpace, Segment, Term

from playgrad.engine import Engine, batch_reset, require_cuda
from playgrad.families import digest, inputs, unpack
from playgrad.files import read, sha
from playgrad.gpu_task import ThrustControl
from playgrad.levels import rotate
from playgrad.nabla import PlayGradTask, State

PLANAR_ROOT = Path("runs/planar")


@dataclass(frozen=True)
class Config:
    family: str = opt("playgrad_family", "Kinetix model package")
    env: str = opt("s/h2_one_wheel_car", "Packaged scene ID", bitwise=True)
    package: str = opt("runs/families/s/h2_one_wheel_car", "Verified package directory", bitwise=True)
    planar: bool = opt(False, "Apply planar constraints to the free-motion model", bitwise=True)


def load_family(package, planar=False):
    """Verify the original scene first. A planar run has its own XML and reset."""
    level, case, reference, info = unpack(package)
    if not planar:
        return level, case, reference, info
    from playgrad.planar import PlanarLevel

    level = PlanarLevel(level.level_id, scene=case["scene"])
    staged = read(PLANAR_ROOT / level.level_id / "manifest.json")
    reset = level.reset()
    expected = {
        "scene_sha256": info["scene_sha256"],
        "active": info["active"],
        "dynamic_ids": list(level.slots),
        "xml_sha256": digest(level.xml),
        "reset_sha256": digest(reset),
    }
    if (staged["level"] != level.level_id
            or staged["original"] != sha(Path(package) / "manifest.json")
            or any(staged["info"].get(k) != v for k, v in expected.items())):
        raise ValueError("Planar model and verified package disagree")
    return (level, dict(case, reset=reset), reference,
            dict(staged["info"], source_xml_sha256=info["xml_sha256"]))


def family_engine(level, case, planar):
    if planar:
        from playgrad.planar_engine import PlanarEngine

        return PlanarEngine(level)
    return Engine(level.model, level.scene, case["reset"])


def verify_planar_states(out, updates, method):
    """Reject dense archives missing live worlds or replacements at any boundary."""
    from playgrad.planar_engine import PlanarState

    pool = "pool" if method == "ppo" else "probs"
    for update in range(updates + 1):
        with np.load(out / f"ckpt/full_{update:06d}.npz", allow_pickle=False) as arrays:
            for group in ("state", pool):
                prefix = f"{group}/.scene."
                if any(prefix + key not in arrays for key in PlanarState._fields):
                    raise ValueError(f"Incomplete planar {group} at update {update}")
                for key, width in (("joint_impulses", 3), ("contact_impulses", 2)):
                    v = arrays[prefix + key]
                    if v.ndim != 3 or v.shape[0] != 32 or v.shape[-1] != width or not np.isfinite(v).all():
                        raise ValueError(f"Invalid planar {group} {key} at update {update}")


def commands(x, active, xp=np):
    """Scatter normalized outputs into the six original motor/thrust bindings."""
    if x.shape[-1] != len(active) or not active:
        raise ValueError("Incorrect number of bound controls")
    x = xp.clip(x, -1.0, 1.0)
    slots = [xp.zeros_like(x[..., 0])] * 6
    for j, b in enumerate(active):
        slots[b] = x[..., j] if b < 4 else 0.5 * (x[..., j] + 1.0)
    return xp.stack(slots, -1)


def features(level, q, v, xp=np):
    def motion(i):
        if i in level.slots:
            k = level.slots[i] * 3
            return xp.concatenate([q[..., k : k + 2], v[..., k : k + 2]], -1)
        fixed = xp.asarray([*level.bodies[i]["position"], 0, 0], q.dtype)
        return xp.broadcast_to(fixed, (*q.shape[:-1], 4))

    pairs = [motion(a) - motion(b) for a, b in level.goal_pairs]
    angles = q[..., 2::3]
    return xp.concatenate([*pairs, xp.sin(angles), xp.cos(angles), v], -1)


def anchor_constraints(level):
    """Linearized equality constraints on perturbations at the initial pose."""
    n = level.model.nv
    rows = []
    for joint in level.joints:
        block = np.zeros((3, n))
        for side, sign in (("a", -1), ("b", 1)):
            body = joint[f"{side}_index"]
            if body not in level.slots:
                continue
            x, y = rotate(joint[f"{side}_relative_pos"], level.bodies[body]["rotation"])
            i = 3 * level.slots[body]
            block[:, i : i + 3] += sign * np.array([[1, 0, -y], [0, 1, x], [0, 0, 1]])
        rows.extend(block[: 3 if joint["is_fixed_joint"] else 2])
    return np.asarray(rows).reshape(-1, n)


def velocities(level, *, evaluation=False):
    """Perturb initial velocities, keeping joint-anchor velocities consistent.

    A fixed independent seed stream defines each split. These are small local
    variants of a known geometry, not held-out layouts. Evaluation starts with
    the exact canonical reset followed by 32 perturbed trials.
    """
    rng = np.random.default_rng(95002 if evaluation else 95001)
    n = 32 if evaluation else 128
    jitter = rng.uniform(-0.08, 0.08, (n, level.model.nv))
    jac = anchor_constraints(level)
    if len(jac):
        jitter -= jitter @ jac.T @ np.linalg.pinv(jac).T
    if np.linalg.norm(jitter) < 1.0e-9:
        raise ValueError("No free velocity directions")
    base = np.asarray(level.reset()["v"])
    return np.vstack((base, base + jitter)) if evaluation else base + jitter


class FamilyControl(ThrustControl):
    """Shared episode masks, randomized reset pool and serialization with H4."""

    def __init__(self, engine, level):
        self.level = level
        self.active = inputs(level)[0]
        if not self.active or not level.goal_pairs:
            raise ValueError("Expected active controls and a goal pair")
        velocity = velocities(level)
        initial = level.reset()
        if "joint_impulses" in initial:
            variants = engine.reset(len(velocity))
        else:
            variants = batch_reset(initial, len(velocity))
        variants = variants._replace(v=jnp.float32(velocity))
        super().__init__(engine, variants)
        self.action_dim = len(self.active)
        self.action_scale = jnp.ones(self.action_dim)
        self.action_origin = jnp.zeros(self.action_dim)
        self.goal_dim = 4 * len(level.goal_pairs)
        seg = (
            Segment("goal_relative_pose_velocity", self.goal_dim),
            Segment("moving_body_sin_cos_velocity", 5 * len(level.moving)),
        )
        self.obs = ObsLayout(seg, 1, (), critic=seg, actor_norm="running")

    def reset(self, key, start):
        scene = jax.tree.map(lambda x: x[start], self.variants)
        return State(
            start, jnp.int32(0), self.action_origin, key, scene, features(self.level, scene.q, scene.v, jnp)
        )

    def restore(self, row):
        # The full state includes both warm-start impulse arrays on planar runs.
        return State(**{**row, "scene": type(self.variants)(**row["scene"])})

    def batch_step(self, state, action):
        ended = self.terminated(state) | self.truncated(state)
        scene = self.engine.step(state.scene, commands(action, self.active, jnp))
        obs = features(self.level, scene.q, scene.v, jnp)
        return tree_where(ended, state, State(state.index, scene.step, action, state.key, scene, obs))

    def reward(self, prev, state, action):
        native, terms = super().reward(prev, state, action)
        if getattr(self, "record_family", False):
            u = commands(action, self.active, jnp)
            terms.update(event=state.scene.event, age=prev.scene.step,
                         timeout=self.truncated(state), saturation=jnp.mean(jnp.abs(action)>=1.),
                         effort=jnp.sum(u*u))
        return native, terms

    def progress_surrogate(self, prev, state, action):
        # Smooth distance progress plus radial closing speed, including the
        # first decision. Use all score pairs and regularize coincident centers.
        before = prev.residual[: self.goal_dim].reshape(-1, 4)
        after = state.residual[: self.goal_dim].reshape(-1, 4)

        def distance(rows):
            return jnp.sqrt(0.01 + jnp.sum(rows[:, :2] ** 2, axis=1))

        d = distance(after)
        closing = -jnp.sum(after[:, :2] * after[:, 2:], axis=1) / d
        r = jnp.mean(jnp.tanh(8 * (distance(before) - d) + 0.3 * closing))
        r = jnp.where(self.terminated(prev) | self.truncated(prev), 0.0, r)
        return r, {"progress": r}


class FamilyTask(PlayGradTask):
    name = "playgrad_family"
    Config = Config
    reward_terms = (Term("native"),)

    def on_update(self, it, tables, outs):
        if outs is None or "event" not in outs.get("terms", {}):
            return {}, {}
        terms,index = jax.device_get((outs["terms"],outs["index"]))
        starts = [[int(t),int(k),int(index[t,k])] for t,k in zip(*np.where(terms["age"]==0))]
        return {}, dict(starts=starts,update=int(it),early_decisions=int((terms["age"]<26).sum()),
                        wins=int((terms["event"]==1).sum()),hazards=int((terms["event"]==-1).sum()),
                        timeouts=int(terms["timeout"].sum()),mean_applied_effort=float(terms["effort"].mean()),
                        action_boundary_fraction=float(terms["saturation"].mean()))

    def build(self, ctx):
        require_cuda()
        import nablaengine
        from nablaengine import jax_ffi

        level, case, _, info = load_family(self.cfg.package, self.cfg.planar)
        if level.level_id != self.cfg.env:
            raise ValueError("Package task mismatch")
        engine = family_engine(level, case, self.cfg.planar)
        env = FamilyControl(engine, level)
        env.record_family = True
        record = {
            "env": level.level_id,
            "objective": "kinetix_native",
            "dense_reward_scale": level.params["dense_reward_scale"],
            "episode_limit": env.limit,
            "active": env.active,
            "reset_pool_sha256": digest(velocities(level).tolist()),
            "physics": {
                "backend": engine.backend,
                "version": nablaengine.__version__,
                "engine": engine.info["engine"],
                "model_sha256": info["xml_sha256"],
            },
        }
        if self.cfg.planar:
            record["physics"].update(
                source_xml_sha256=info["source_xml_sha256"],
                library_signature=info["library_signature"],
                reset_sha256=info["reset_sha256"],
            )
        jax_ffi.read_diagnostics(reset=True)
        return Built(
            env,
            SamplerSpace("env", 0),
            record,
            tuple(ctx["batch_sizes"]),
            diagnostics=jax_ffi.read_diagnostics,
        )
