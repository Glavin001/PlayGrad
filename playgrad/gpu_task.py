"""Closed-loop Kinetix thrust control through NablaEngine and NablaPO."""
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
from nablapo.config.schema import ConfigError, opt
from nablapo.core.tree import tree_where
from nablapo.tasks.api import Built, SamplerSpace, Segment, ObsLayout, Term

from playgrad.engine import Engine, State as PhysicsState, load_case, require_cuda
from playgrad.files import read, sha
from playgrad.nabla import Control, PlayGradTask, State

def features(q, v):
    """Relative position and velocity of the h4 agent and target. No clock or seed."""
    return jnp.concatenate((q[..., :2]-q[..., 6:8], v[..., :2]-v[..., 6:8]), -1)


@dataclass(frozen=True)
class Config:
    # NablaPO validates base TOML values before applying overrides. Validate
    # these two fields together once the merged configuration exists.
    family: str = opt("playgrad_cuda", "PlayGrad GPU task")
    env: str = opt("thrust", "h4 generated variants", bitwise=True)
    fixtures: str = opt("fixtures", "Directory of serialized training cases", bitwise=True)

    def __post_init__(self):
        if self.family != "playgrad_cuda" or self.env != "thrust":
            raise ConfigError("playgrad_cuda requires task.env=thrust")


def load_variants(root, model_sha):
    variants = read(root / "variants.json")
    if not variants or any(v["model_sha256"] != model_sha for v in variants):
        raise ValueError("Training variants must belong to the loaded h4 model")
    states = [row["reset"] for row in variants]
    if any(s["step"] or s["event"] or s["terminated"] or s["truncated"] for s in states):
        raise ValueError("Expected initial states for GPU training")
    return PhysicsState(*(jnp.asarray([s[key] for s in states],
                                      jnp.int32 if key in ("event", "step") else jnp.float32)
                          for key in PhysicsState._fields))


class ThrustControl(Control):
    """One fresh action per decision. Native contact scores stay in scene.score."""

    def __init__(self, engine, variants):
        super().__init__("thrust")
        self.engine = engine
        self.variants = variants
        self.limit = engine.scene["env_params"]["max_timesteps"]
        self.dt = engine.scene["static_env_params"]["frame_skip"] * engine.scene["env_params"]["dt"]
        seg = (Segment("relative_pose_velocity", 4),)
        self.obs = ObsLayout(seg, 1, (), critic=seg, actor_norm="running")

    def reset(self, key, start):
        scene = jax.tree.map(lambda x: x[start], self.variants)
        return State(start, jnp.int32(0), self.action_origin, key, scene, features(scene.q, scene.v))

    def with_age(self, state, ages):
        # Native resets always begin at tick zero, even in the initial sampler pool.
        return state

    def terminated(self, state):
        return state.scene.event != 0

    def truncated(self, state):
        return (state.scene.step >= self.limit) & ~self.terminated(state)

    def reward(self, prev, state, action):
        # Same score as the shared Kinetix step, including the native dense
        # distance delta and the first role event. No derivatives of contact IDs.
        masked = self.terminated(prev) | self.truncated(prev)
        native = jnp.where(masked, 0., state.scene.reward)
        terms = {"native": native}
        if getattr(self, "record_decisions", False):
            terms.update(event=state.scene.event, age=prev.scene.step, saturated=jnp.mean(jnp.abs(action)>=1),
                         raw=jnp.mean(action), applied=jnp.mean(jnp.clip((action+1)*.5,0,1)))
        return native, terms

    def alignment_surrogate(self, prev, state, action):
        # Align relative motion toward the target during descent. No derivative
        # of an overlap predicate or an analytical simulation in the learner.
        x, y, vx, vy = state.residual
        cross = (x*vy-y*vx) / jnp.sqrt(1.+vy*vy)
        r = 1./(1.+4.*cross**2+.1*x*x)
        r = jnp.where(self.terminated(prev) | self.truncated(prev), 0., r)
        return r, {"alignment": r}

    def batch_reset(self, key, n):
        select_key, row_key = jax.random.split(key)
        indices = jax.random.randint(select_key, (n,), 0, self.variants.q.shape[0])
        return jax.vmap(self.reset)(jax.random.split(row_key, n), indices)

    def batch_step(self, state, action):
        strength = jnp.clip(.5*(action[:, 0]+1.), 0., 1.)
        controls = jnp.zeros((action.shape[0], 6), action.dtype).at[:, 4].set(strength)

        ended = self.terminated(state) | self.truncated(state)
        scene = self.engine.step(state.scene, controls)
        next_state = State(state.index, scene.step, action, state.key, scene, features(scene.q, scene.v))
        return tree_where(ended, state, next_state)

    def step(self, state, action):
        batch = self.batch_step(jax.tree.map(lambda x: x[None], state), action[None])
        return jax.tree.map(lambda x: x[0], batch)

    def compact(self, state):
        return {**state._asdict(), "scene": state.scene._asdict()}

    def restore(self, row):
        return State(**{**row, "scene": PhysicsState(**row["scene"])})


class ThrustTask(PlayGradTask):
    name = "playgrad_cuda"
    reward_terms = (Term("native"),)
    Config = Config

    def on_update(self, it, tables, outs):
        if outs is None or "event" not in outs.get("terms", {}):
            return {}, {}
        import numpy as np
        data, indices = jax.device_get((outs["terms"],outs["index"]))
        starts = [[int(t),int(k),int(indices[t,k])] for t,k in zip(*np.where(data["age"]==0))]
        return {}, dict(starts=starts, native_update=int(it), early_decisions=int((data["age"]<26).sum()),
                        wins=int((data["event"]==1).sum()),hazards=int((data["event"]==-1).sum()),
                        timeouts=int(((data["event"]==0)&(data["age"]==255)).sum()),
                        raw=float(data["raw"].mean()), thrust=float(data["applied"].mean()),
                        saturation=float(data["saturated"].mean()))

    def build(self, ctx):
        require_cuda()
        import nablaengine
        from nablaengine import jax_ffi

        root = Path(self.cfg.fixtures)
        model, scene, reset = load_case(root)
        if scene["static_env_params"]["frame_skip"] != 2:
            raise ValueError("h4 training requires two physics ticks per decision")
        model_sha = sha(root / "h4.xml")
        variants = load_variants(root, model_sha)
        engine = Engine(model, scene, reset)
        env = ThrustControl(engine, variants)
        env.record_decisions = True
        record = dict(env=self.cfg.env, objective="kinetix_native", dense_reward_scale=scene["env_params"]["dense_reward_scale"], decisions_per_action=1, episode_limit=env.limit, variants_sha256=sha(root / "variants.json"),
                      physics=dict(backend=engine.backend, version=nablaengine.__version__,
                                   engine=engine.info["engine"], model_sha256=model_sha))
        jax_ffi.read_diagnostics(reset=True)
        return Built(env, SamplerSpace("env", 0), record, tuple(ctx["batch_sizes"]),
                     diagnostics=jax_ffi.read_diagnostics)
