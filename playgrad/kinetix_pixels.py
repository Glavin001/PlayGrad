"""Detached H4 and general Kinetix RGB from public PlayGrad geometry.

Matches the pixel conventions of Kinetix's MIT-licensed renderer_pixels.py
(Michael Matthews, notices/Kinetix.txt). Reads installed local texture assets
only. No reference simulator, JaxGL, browser or learner is required.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

ASSETS = Path(__file__).resolve().parents[1] / "upstream/Kinetix/kinetix/assets"
ROLE = np.float32([[160, 160, 160], [0, 204, 0], [0, 102, 204], [255, 102, 102]])
BINDING = np.float32([[255, 255, 255], [255, 255, 0], [255, 0, 255], [0, 255, 255], [255, 153, 51]])


@lru_cache(None)
def _texture(name):
    # File row order becomes the world Y axis. The thruster points along X.
    with Image.open(ASSETS / (name + ".png")) as source:
        rgba = np.asarray(source.convert("RGBA")).copy()
    rgba[..., 3] = 255 * (rgba[..., 3] == 255)
    size = 16 if name == "thruster" else 6
    image = Image.fromarray(rgba).resize((size, size), Image.Resampling.NEAREST)
    tile = np.float32(image).transpose(1, 0, 2)
    return np.rot90(tile, 3) if name == "thruster" else tile


def _rotate(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.float32([[c, -s], [s, c]])


def _bounds(screen, minimum, maximum):
    """Clip in the padded pixel grid before sampling integer locations."""
    x0, y0 = np.maximum(np.floor(minimum), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(maximum) + 1, screen.shape[:2]).astype(int)
    if x0 >= x1 or y0 >= y1:
        return None
    return (
        screen[x0:x1, y0:y1],
        np.arange(x0, x1, dtype="f")[:, None],
        np.arange(y0, y1, dtype="f")[None, :],
    )


def _polygon(screen, vertices, color, edge, lower, upper, pad):
    box = _bounds(screen, np.maximum(vertices.min(0), lower), np.minimum(vertices.max(0), upper))
    if box is None:
        return
    dest, x, y = box
    x, y = x + pad, y + pad
    v = vertices + pad
    distance = np.full(dest.shape[:2], -np.inf, np.float32)
    for a, b in zip(v, np.roll(v, -1, axis=0), strict=True):
        length = np.linalg.norm(b - a)
        if not length:
            return  # Pinned four-edge shader rejects a degenerate edge.
        signed = ((a[0] - x) * (b[1] - y) - (a[1] - y) * (b[0] - x)) / length
        np.maximum(distance, signed, out=distance)
    dest[distance <= 0] = 0
    dest[distance <= -edge] = color


def _circle(screen, pose, center, radius, color, edge, lower, upper, pad):
    box = _bounds(screen, np.maximum(center - radius, lower), np.minimum(center + radius, upper))
    if box is None:
        return
    dest, x, y = box
    dx, dy = x - center[0], y - center[1]
    dist = np.sqrt(dx**2 + dy**2)
    # The orientation mark remains one pixel wide on each side at every scale.
    n = np.float32([np.sin(pose[2]), -np.cos(pose[2])])
    cx, cy = center + pad
    line = abs(dx * (cy + n[1] - (y + pad)) - dy * (cx + n[0] - (x + pad))) < 1
    radial = line & (dx * n[0] + dy * n[1] <= 0)
    dest[dist <= radius] = 0
    dest[(dist <= radius - edge) & ~radial] = color


def _decal(dest, tile, i, j, tint, mask=True, thruster=False):
    tex = tile[np.clip(i, 0, len(tile) - 1), np.clip(j, 0, len(tile) - 1)]
    match = mask & (tex[..., 3] == 255)
    colors = tex[..., :3]
    if thruster:
        colors[i < 9] *= tint / 255
    else:
        colors *= tint / 255
    dest[match] = colors[match]


class Camera:
    """One camera per normalized scene. The scene is static, q is per frame."""

    def __init__(self, scene, *, downscale=None):
        fixed, params, objects = scene["static_env_params"], scene["env_params"], scene["env_state"]
        scale = fixed["downscale"] if downscale is None else downscale
        if scale not in (1, 2, 4) or type(scale) is not int:
            raise ValueError("Choose Kinetix downscale 1, 2 or 4")
        self.scale = scale
        self.ppu = params["pixels_per_unit"] // scale
        self.step_dt = params["dt"]
        self.joint_correction = np.float32(params["baumgarte_coefficient_joints_p"])
        self.dt = self.step_dt * fixed["frame_skip"]
        self.gravity = objects["gravity"][1]
        self.size = tuple(n // scale for n in fixed["screen_dim"])
        self.edge = 2 // scale
        self.margin = fixed["max_shape_size"]
        self.pad = self.margin * self.ppu
        self.bodies = objects["polygon"] + objects["circle"]
        self.poses = np.float32([[*b["position"], b["rotation"]] for b in self.bodies])
        self.slots = [i for i, b in enumerate(self.bodies) if b["active"] and b["inverse_mass"]]
        self.first = fixed["num_static_fixated_polys"]
        self.circles = len(objects["polygon"])
        self.joints = [j for j in objects["joint"] if j["active"]]
        self.thrusters = [t for t in objects["thruster"] if t["active"]]
        self.base = np.full((*self.size, 3), 255, np.float32)
        # The source draws the floor once but suppresses the three boundary
        # walls. They are simulation geometry only.
        floor = self.bodies[0]
        vertices = self._project(self.poses[0, :2] + np.float32(floor["vertices"]))
        _polygon(self.base, vertices, ROLE[floor["role"]] * 0.5, self.edge, [0, 0], self.size, self.pad)

    def _project(self, pos):
        # Keep the padded origin during float32 conversion. Rounding here is
        # visible at tangencies and on the floor.
        return (pos + self.margin) * self.ppu - self.pad

    def _joint_centers(self, poses, state):
        """Recover the marker cache from q/v without changing the rendered bodies."""
        stepped = state["step"] > 0
        if stepped and self.joints:
            velocity = np.asarray(state["v"], dtype=np.float32)
            if velocity.shape != (3 * len(self.slots),) or not np.isfinite(velocity).all():
                raise ValueError("Expected one finite velocity triple per moving shape")
            poses = poses.copy()
            poses[self.slots] -= self.step_dt * velocity.reshape(-1, 3)

        def anchor(joint, side):
            i = joint[side + "_index"]
            pose = poses[i]
            point = pose[:2] + _rotate(pose[2]) @ np.float32(joint[side + "_relative_pos"])
            return i, point, np.float32(self.bodies[i]["inverse_mass"])

        if not stepped:
            return [anchor(j, "a")[1] for j in self.joints]

        # Jax2D's make_joint_resolver_fn stores each marker before its own
        # correction, while later corrections may also move linked bodies.
        # Its correction preserves this pair's mass center and multiplies
        # the anchor separation by (1 - k). Reverse the sweep to recover
        # earlier markers, then restore draw order. Clipping is irreversible.
        k = self.joint_correction
        centers = []
        for joint in reversed(self.joints):
            ia, a, ma = anchor(joint, "a")
            ib, b, mb = anchor(joint, "b")
            center = (a / ma + b / mb) / (1 / ma + 1 / mb) if ma and mb else a if not ma else b
            centers.append(center)
            if ma + mb and 0 < k < 1:
                delta = (b - a) * (k / (1 - k)) / (ma + mb)
                poses[ia, :2] -= delta * ma
                poses[ib, :2] += delta * mb
        return reversed(centers)

    def _joint(self, image, point, joint):
        center = self._project(point)
        width = 6 // self.scale
        origin = np.rint(center - width // 2).astype(int)
        color = BINDING[
            1 + joint["motor_binding"] if joint["motor_on"] and not joint["is_fixed_joint"] else 0
        ]
        box = _bounds(image, origin, origin + width - 1)
        if box is None:
            return
        dest, x, y = box
        if width == 1:
            dest[:] = color
        else:
            tile = _texture("fjoint" if joint["is_fixed_joint"] else "rjoint")
            i = np.rint(6 * (x - origin[0]) / (width - 1) - 0.5).astype(int)
            j = np.rint(6 * (y - origin[1]) / (width - 1) - 0.5).astype(int)
            _decal(dest, tile, i, j, color)

    def _thruster(self, image, pose, thruster):
        center = np.rint(
            self._project(pose[:2] + _rotate(pose[2]) @ np.float32(thruster["relative_position"]))
        )
        width = 16 // self.scale
        patch = int(width * np.sqrt(2)) + 1
        origin = center - patch // 2
        box = _bounds(image, origin, origin + patch - 1)
        if box is None:
            return
        dest, x, y = box
        r = _rotate(-pose[2] - np.float32(thruster["rotation"]))
        u, v = r @ np.stack(np.broadcast_arrays(x - center[0], y - center[1])).reshape(2, -1)
        uv = np.stack((u, v)).reshape((2, *dest.shape[:2])) / width + 0.5
        visible = np.all((uv >= 0) & (uv <= 1), axis=0)
        i, j = np.rint(16 * uv - 0.5 + 0.001).astype(int)
        _decal(dest, _texture("thruster"), i, j, BINDING[1 + thruster["thruster_binding"]], visible, True)

    def render(self, state):
        """World-up float32 RGB, indexed by [x, y], with channels in [0, 255]."""
        q = np.asarray(state["q"], dtype=np.float32)
        if q.shape != (3 * len(self.slots),) or not np.isfinite(q).all():
            raise ValueError("Expected one finite pose triple per moving shape")
        poses = self.poses.copy()
        poses[self.slots] = q.reshape(-1, 3)
        image = self.base.copy()
        for i in range(self.first, len(self.bodies)):
            b = self.bodies[i]
            if not b["active"]:
                continue
            p = poses[i]
            color = ROLE[b["role"]] * (1.0 if b["inverse_mass"] else 0.5)
            lower = np.floor(self._project(p[:2] - self.margin / 2))
            upper = lower + self.pad - 1
            if i < self.circles:
                vertices = self._project(p[:2] + np.float32(b["vertices"]) @ _rotate(p[2]).T)
                _polygon(image, vertices, color, self.edge, lower, upper, self.pad)
            else:
                _circle(
                    image,
                    p,
                    self._project(p[:2]),
                    np.float32(b["radius"]) * self.ppu,
                    color,
                    self.edge,
                    lower,
                    upper,
                    self.pad,
                )
        for joint, center in zip(self.joints, self._joint_centers(poses, state), strict=True):
            self._joint(image, center, joint)
        for thruster in self.thrusters:
            self._thruster(image, poses[thruster["object_index"]], thruster)
        return image

    def observation(self, state):
        """Kinetix pixel observation and decision clock. Gravity is a separate field."""
        return {
            "image": self.render(state) / 255,
            "global_info": np.float32([self.gravity / 10]),
            "timestamp_s": state["step"] * self.dt,
        }

    def rgb(self, state):
        """Display RGB, indexed by [row, column], origin at the top left."""
        return np.rint(self.render(state).transpose(1, 0, 2)[::-1]).astype(np.uint8)

    def frames(self, states):
        """A deterministic batch of observations for one level."""
        return np.stack([self.rgb(s) for s in states])
