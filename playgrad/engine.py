"""NablaEngine backend for normalized Kinetix scenes. CPU imports do not initialize CUDA."""
import hashlib
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from playgrad.files import read
from playgrad import overlaps
from playgrad.physics import COLORS
from playgrad.levels import Level


def load_case(directory):
    root = Path(directory)
    scene, reset = (read(root / f"h4-{name}.json") for name in ("scene", "reset"))
    level = Level("s/h4_thrust_aim", scene=scene)
    if level.xml != (root/"h4.xml").read_text() or reset != level.reset():
        raise ValueError("Scene, reset and MJCF are out of sync")
    return level.model, scene, reset


def check_codegen(model, arch="sm_89"):
    """Offline check of the actual generator. No nvcc invocation or device query."""
    import nablaengine
    from nablaengine import engines, jax_ffi
    from nablaengine.model import capability

    report = capability.check_forest(model, foot_pairs=[])
    if not report.ok() or engines.name(model) != "forest":
        raise ValueError(f"Unsupported forest model: {report.errors()}")
    plan = jax_ffi.build_plan(model, [], arch)
    units = {path: hashlib.sha256(source.encode()).hexdigest()
             for path, source in plan["units"].items()}
    return dict(engine=nablaengine.__version__, target=arch, generator="forest",
                units=units, forward_unit=plan["forward_unit"], warnings=report.codes("warn"),
                compiled=False, gpu_verified=False)


class State(NamedTuple):
    q: jax.Array
    v: jax.Array
    warm: jax.Array
    distance: jax.Array
    step: jax.Array
    event: jax.Array
    reward: jax.Array
    score: jax.Array


def batch_reset(reset, n):
    def fill(key, dtype=jnp.float32):
        return jnp.repeat(jnp.asarray(reset[key], dtype)[None], n, axis=0)
    return State(fill("q"), fill("v"), fill("warm"), fill("distance"),
                 fill("step", jnp.int32), fill("event", jnp.int32), fill("reward"), fill("score"))


def pair_products(model, scene):
    s = scene["env_state"]
    bodies = s["polygon"] + s["circle"]
    roles = np.array([bodies[int(model.geom(i).name.removeprefix("shape"))]["role"]
                      for i in range(model.ngeom)], dtype=np.int32)
    return jnp.asarray(roles[model.pair_geom1] * roles[model.pair_geom2])


def contact_event(pairs, dist, products):
    # Pair IDs preserve MJCF ordering even when geom1 and geom2 are swapped.
    values = jnp.where((pairs >= 0) & (dist <= 0), products[pairs], 0)
    return jnp.where(jnp.any(values == 3, axis=1), -1, jnp.any(values == 2, axis=1).astype(jnp.int32))


def require_cuda():
    if jax.default_backend() != "gpu" or "NVIDIA" not in jax.devices()[0].device_kind:
        raise RuntimeError("nabla_cuda requires NVIDIA CUDA and GPU-enabled JAX")


def require_sphere_rays():
    import nablaengine
    # 1.0.5 also exposes jax_rays.cast, but it treats every object as a box.
    if nablaengine.__version__ == "1.0.5":
        raise RuntimeError("NablaEngine 1.0.5 ray slots only support boxes. Use --physics-only "
                           "for the control and 1.1.0 for the h4 sphere camera.")


class Engine:
    """Batched, pre-reset dynamics. Callers mask or reset finished rows."""
    backend = "nabla_cuda"

    def __init__(self, model, scene, reset):
        require_cuda()
        from nablaengine import jax_ffi
        self.model, self.scene, self.initial = model, scene, reset
        self.level = Level(model.names.split(b"\0")[0].decode(), scene=scene)
        if self.level.reset() != reset or model.nu != self.level.model.nu:
            raise ValueError("Scene and model use different state or actuator layouts")
        self.info = jax_ffi.init(model=model, foot_pairs=[])
        self.products = pair_products(model, scene)
        self.integrate = jax_ffi.make_step(iterations=int(model.opt.iterations), substeps=1, contacts=True)
        self.decode = jax_ffi.contact_table

    def reset(self, n):
        return batch_reset(self.initial, n)

    def step(self, state, action):
        return self._step(state, action, False)

    def trace_step(self, state, action):
        """Return physical substeps for independent KinetixEnv scoring off device."""
        return self._step(state, action, True)

    def _step(self, state, action, trace):
        n = state.q.shape[0]
        if action.shape != (n, 6):
            raise ValueError("Expected (batch, 6) Kinetix continuous actions")
        q, v, warm = state[:3]
        tape = []
        result, distance = jnp.zeros_like(state.event), state.distance
        friction = jnp.ones(n, dtype=q.dtype)  # foot_pairs=[] so all material values come from the MJCF
        com = jnp.zeros((n, self.info["com_words"]), dtype=q.dtype)
        for _ in range(self.scene["static_env_params"]["frame_skip"]):
            before = q
            ctrl = self.level.controls(q, v, action, xp=jnp)
            q, v, warm, packed = self.integrate(q, v, warm, ctrl, friction, com)
            q, v = self.level.clip(q, v, jnp)
            table = self.decode(jax.lax.stop_gradient(packed))
            if trace:
                tape.append((q,v,table["pair"],table["dist"]))
            event = contact_event(table["pair"], table["dist"], self.products)
            if self.level.score_pairs:
                event = overlaps.include(self.level, jax.lax.stop_gradient(before), event, xp=jnp)
            # First event and its distance, but always return the end-of-window poses.
            distance = jnp.where(result == 0, self.level.distance(q, jnp), distance)
            result = jnp.where(result == 0, event, result)
        step = state.step + 1
        _, _, reward, distance = self.level.outcome(step, result, state.distance, distance, jnp)
        nxt = State(q, v, warm, distance, step, result, reward, state.score + reward)
        if trace:
            return nxt, tuple(jnp.stack(x, axis=1) for x in zip(*tape, strict=True))
        return nxt


def ray_objects(model, q):
    """Pack world positions, row-major rotations and primitive sizes for jax_rays."""
    n = q.shape[0]
    # MJCF orders fixed shapes before moving ones, independently of source IDs.
    poses = []
    for i, body in enumerate(model.geom_bodyid):
        if body:
            first = model.jnt_qposadr[model.body_jntadr[body]] - 2
            poses.append(q[:, first:first+3])
        else:
            poses.append(jnp.zeros((n, 3), q.dtype))
    moving = jnp.stack(poses, axis=1)
    quat = model.geom_quat
    theta = moving[..., 2] + jnp.asarray(2*np.arctan2(quat[:, 3], quat[:, 0]), q.dtype)
    c, s = jnp.cos(theta), jnp.sin(theta)
    z = jnp.zeros_like(c)
    rot = jnp.stack([c, -s, z, s, c, z, z, z, jnp.ones_like(c)], axis=-1)
    x, y, height = jnp.asarray(model.geom_pos, q.dtype).T
    c, s = jnp.cos(moving[..., 2]), jnp.sin(moving[..., 2])
    pos = moving.at[..., 2].set(0) + jnp.stack((c*x-s*y, s*x+c*y, z+height), -1)
    sizes = np.array(model.geom_size)
    sizes[model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE, 2] = -1.
    return jnp.concatenate([pos, rot, jnp.broadcast_to(sizes, pos.shape)], axis=-1)


def color_ids(ids, scene, shape_ids=None):
    from nablaengine.sensors.raycore import ID_OBJECT
    s = scene["env_state"]
    palette = [list(bytes.fromhex(COLORS[b["role"]][1:])) for b in s["polygon"] + s["circle"]]
    if shape_ids is not None:
        palette = [palette[i] for i in shape_ids]
    rgb = jnp.asarray(palette, dtype=jnp.uint8)[jnp.maximum(ids-ID_OBJECT, 0)]
    return jnp.where((ids >= ID_OBJECT)[..., None], rgb, jnp.uint8([23, 29, 44]))


def _source_layers(model, shapes, first):
    """Give each rendered surface its own depth range for one orthographic cast.

    Kinetix paints the floor, then visible polygons and circles in slot order.
    For a box viewed from +Z only the top face is visible. For a sphere, the
    whole front hemisphere is visible. Move that hemisphere in front of every
    earlier shape. Sorting ties alone fails where curved surfaces overlap.
    These are render-only Z values. Geometry, dynamics and XY are unchanged.
    """
    order = sorted((i for i, slot in enumerate(shapes) if slot == 0 or slot >= first),
                   key=shapes.__getitem__)
    heights = []
    top = 0.
    for i in order:
        top += 1. / 1024
        kind = model.geom_type[i]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            heights.append(top - model.geom_size[i, 2])
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            heights.append(top)
            top += model.geom_size[i, 0]
        else:
            raise ValueError("Kinetix source layers support boxes and spheres")
    # Keep every front surface strictly inside the 10 m ray from Z=2.
    if top >= 9.5:
        raise ValueError("Kinetix source layers exceed the sensor depth range")
    return order, np.float32(heights) - np.float32(max(0., top - 1.5))


class Camera:
    """Detached orthographic role RGB. source_layers selects the Kinetix grid
    and painter order. floor_last=False retains historical MJCF ray order.
    """

    def __init__(self, model, scene, size=125, *, floor_last=True, source_layers=False):
        require_cuda()
        require_sphere_rays()
        from nablaengine.sensors import jax_rays
        jax_rays.setup()
        self.model, self.scene, self.size = model, scene, size
        shapes = [int(model.geom(i).name.removeprefix("shape")) for i in range(model.ngeom)]
        # Kinetix paints the floor behind the other polygons. The closest ray hit
        # wins, with the first object breaking ties. Leave all other ties in place.
        order = list(range(model.ngeom))
        self.layer_z = None
        if source_layers:
            if not floor_last:
                raise ValueError("Source layers require the floor behind other shapes")
            first = scene["static_env_params"]["num_static_fixated_polys"]
            order, self.layer_z = _source_layers(model, shapes, first)
        elif floor_last:
            order.sort(key=lambda i: shapes[i] == 0 and model.geom_bodyid[i] == 0)
        self.order = tuple(order)
        self.shape_ids = [shapes[i] for i in order]
        # Kinetix samples integer grid positions. Earlier sensors used pixel centers.
        r = (np.arange(size, dtype=np.float32)+(0. if source_layers else .5)) * (5./size)
        x, y = np.meshgrid(r, r[::-1])
        self.off = np.stack([x, y, np.zeros_like(x)], axis=-1).reshape(-1, 3)
        self.dirs = np.broadcast_to(np.float32([0, 0, -1]), self.off.shape)
        self.cone = jax_rays.cone(self.dirs, self.off)
        self.cast = jax_rays.cast

    def pack(self, q):
        """World-space ray objects in the order of self.shape_ids."""
        objects = ray_objects(self.model, q)[:, self.order, :]
        if self.layer_z is not None:
            objects = objects.at[:, :, 2].set(self.layer_z)
        return objects

    def render(self, q):
        n = q.shape[0]
        sensor = jnp.broadcast_to(jnp.float32([0., 0., 2.]), (n, 3))
        rot = jnp.broadcast_to(jnp.eye(3), (n, 3, 3))
        objects = self.pack(q)
        _, ids, _ = self.cast(sensor, rot, self.off, self.dirs, objects=objects,
                              cone_cs=self.cone, robot=False)
        return color_ids(ids, self.scene, self.shape_ids).reshape(n, self.size, self.size, 3)
