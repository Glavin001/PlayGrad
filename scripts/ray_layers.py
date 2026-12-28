"""Replay existing body states on CPU to isolate ray ordering and camera sampling."""

import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from playgrad.files import read, sha, write
from playgrad.kinetix_pixels import Camera
from playgrad.levels import Level
from scripts import sensor_alignment as audit
from scripts.render_metrics import ROLES, assign, pair

ROOT = Path("reports/sensor-alignment")
H9 = "s/h9_explode_then_thrust_over"
CASES = [
    (H9, 0),
    (H9, 2),
    ("l/h6_lorry", 0),
    ("l/hard_cartpole_wheels", 2),
    ("m/arm_hard", 0),
    ("l/mjc_half_cheetah", 6),
]
MODES = (
    "floor_last",
    "tie_only",
    "layers",
    "grid",
    "layers_grid",
    "source_layers",
    "public",
    "recomputed",
)


def source_replay(level, records, cast):
    """Use the same Camera.pack and Camera.render paths as a device caller."""
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from nablaengine.sensors import jax_rays

    from playgrad import engine

    audit.require(jax.default_backend() == "cpu", "CPU only")
    with (
        patch.object(engine, "require_cuda"),
        patch.object(jax_rays, "setup"),
        patch.object(jax_rays, "cast", cast),
    ):
        camera = engine.Camera(level.model, level.scene, source_layers=True)
        return np.asarray(
            camera.render(jnp.array(records[:, :, :3].reshape(len(records), -1)))
        )


def ordered_hits(single_hits, shapes, first):
    """Composite in source slot order, ignoring simulation-only walls."""
    # Source polygon 0 is the floor. Circle indices follow all polygon slots.
    # A later valid slot wins even if it is farther from the 3D ray origin.
    keep = (shapes == 0) | (shapes >= first)
    return np.where(single_hits & keep[None, :, None], shapes[None, :, None], -1).max(
        axis=1
    )


def ray_modes(level, records, cast):
    import jax.numpy as jnp
    from nablaengine.sensors.raycore import ID_OBJECT

    from playgrad.engine import color_ids, ray_objects

    n = len(records)
    shapes = np.array(level.shape_ids)
    objects = np.asarray(
        ray_objects(level.model, jnp.array(records[:, :, :3].reshape(n, -1)))
    )
    size = audit.N
    first = level.scene["static_env_params"]["num_static_fixated_polys"]
    reverse = np.argsort(-shapes)
    palette = np.array(
        color_ids(jnp.arange(-1, int(shapes.max()) + 1) + ID_OBJECT, level.scene)
    )
    for key, offset in (("layers", 0.5), ("layers_grid", 0)):
        axis = (np.arange(size, dtype=np.float32) + offset) * (5.0 / size)
        x, y = np.meshgrid(axis, axis[::-1])
        rays = np.stack((x, y, np.zeros_like(x)), axis=-1).reshape(-1, 3)

        def hit(rows, rays=rays):
            batch = len(rows)
            return (
                cast(
                    np.tile([0.0, 0.0, 2.0], (batch, 1)),
                    np.tile(np.eye(3), (batch, 1, 1)),
                    rays,
                    np.broadcast_to(np.float32([0, 0, -1]), rays.shape),
                    objects=rows,
                    cone_cs=None,
                    robot=False,
                )[1]
                - ID_OBJECT
            )

        if offset:
            idx = hit(objects[:, reverse])
            reorder = np.where(idx >= 0, shapes[reverse][np.maximum(0, idx)], -1)
            yield "tie_only", palette[reorder + 1].reshape(n, size, size, 3)
        else:
            # No occlusion changes except suppression of the three invisible
            # boundary colliders and the same floor-last priority as production.
            keep = (
                np.where(shapes >= first)[0].tolist()
                + np.where(shapes == 0)[0].tolist()
            )
            idx = hit(objects[:, keep])
            grid = np.where(idx >= 0, shapes[keep][np.maximum(0, idx)], -1)
            yield "grid", palette[grid + 1].reshape(n, size, size, 3)
        coverage = hit(objects.reshape(-1, 1, 15)).reshape(n, len(shapes), -1) >= 0
        ids = ordered_hits(coverage, shapes, first)
        yield key, palette[ids + 1].reshape(n, size, size, 3)


class Recomputed(Camera):
    """Match the imported-state protocol's Jax2D anchor, without simulating."""

    def _joint_centers(self, poses, state):
        # jax2d.engine.recompute_global_joint_positions uses the current A anchor,
        # the same branch used at reset by the public CPU camera.
        return super()._joint_centers(poses, {"step": 0})


def native_cues(level, ids, state, reference, candidate):
    placed = dict(zip(ids, state, strict=True))
    bodies = []
    for body in level.active:
        if body["role"] in ROLES:
            pose = placed.get(body["id"])
            if pose is not None:
                body = {**body, "position": pose[:2], "rotation": float(pose[2])}
            bodies.append(body)
    a, b = (assign(bodies, rgb, True) for rgb in (reference, candidate))
    return [
        pair(
            a[obj["id"]],
            b[obj["id"]],
            audit.N,
            audit.N,
            body=obj["id"],
            role=ROLES[obj["role"]],
        )
        for obj in bodies
    ]


def panel(folder, pictures):
    sheet = Image.new("RGB", (935, 1010), "#172537")
    pen = ImageDraw.Draw(sheet)
    columns = (
        "native",
        "floor_last",
        "tie_only",
        "layers",
        "grid",
        "source_layers",
        "recomputed",
    )
    for i, label in enumerate(
        (
            "Original",
            "Floor last",
            "Tie order",
            "Layers",
            "Grid",
            "Source layers",
            "CPU camera*",
        )
    ):
        pen.text((14 + 130 * i, 10), label, fill="white")
    for row, (name, t) in enumerate(CASES):
        y = 35 + 161 * row
        pen.text((14, y), f"{name}    /    decision {t}", fill="#bddef5")
        for i, method in enumerate(columns):
            sheet.paste(
                Image.fromarray(pictures[name, t, method]), (14 + 130 * i, y + 19)
            )
    sheet.save(folder / "examples.png")


def run(folder):
    archive = read(ROOT / "alignment.json")
    baseline = read(ROOT / "floor-last/comparison.json")
    assert sha(ROOT / "native.npz") == archive["native_sha256"]
    cast = audit.host_cast()
    cues = {k: [] for k in MODES}
    examples = {}
    rgb = {}
    differences = {}
    totals = {k: Counter() for k in MODES}
    with np.load(ROOT / "native.npz") as data:
        for index, (name, row) in enumerate(audit.catalog().items(), 1):
            directory, info = audit.source(name, row)
            ids, records = audit.poses(name, info)
            level = Level(name)
            np.testing.assert_array_equal(ids, list(level.slots))
            np.testing.assert_array_equal(records, data[name + "-poses"])
            original = data[name]
            with Image.open(directory / "mixed.png") as strip:
                device = np.stack(
                    np.split(np.asarray(strip.convert("RGB")), len(records), axis=1)
                )
            np.testing.assert_array_equal(audit.replay(level, records, cast), device)
            frames = {"floor_last": audit.replay(level, records, cast, corrected=True)}
            frames.update(ray_modes(level, records, cast))
            frames["source_layers"] = source_replay(level, records, cast)
            rgb[name] = sha256(frames["source_layers"].tobytes()).hexdigest()
            diff = np.any(frames["source_layers"] != frames["layers_grid"], axis=3).sum(
                (1, 2)
            )
            if diff.any():
                differences[name] = diff.tolist()
            states = [
                {"step": t, "q": state[:, :3].ravel(), "v": state[:, 3:].ravel()}
                for t, state in enumerate(records)
            ]
            frames["public"] = Camera(level.scene).frames(states)
            frames["recomputed"] = Recomputed(level.scene).frames(states)
            for key, stack in frames.items():
                measure = (
                    native_cues
                    if key in ("public", "recomputed")
                    else audit.observations
                )
                delta = np.any(stack != frames["floor_last"], axis=3)
                totals[key].update(
                    changed_frames=int(delta.any((1, 2)).sum()),
                    changed_pixels=int(delta.sum()),
                    exact_native_frames=int((stack == original).all((1, 2, 3)).sum()),
                )
                for t, state in enumerate(records):
                    observations = measure(level, ids, state, original[t], stack[t])
                    cues[key].extend(
                        dict(level=name, step=t, **r) for r in observations
                    )
                    if (name, t) in CASES:
                        examples[name, t, key] = stack[t]
                        examples[name, t, "native"] = original[t]
            if index % 15 == 0:
                print(index, name, flush=True)
    results = {}
    for key, measures in cues.items():
        change = Counter()
        errors = []
        for ref, item in zip(cues["floor_last"], measures, strict=True):
            assert all(
                item[attr] == ref[attr]
                for attr in ("level", "step", "body", "role", "original")
            )
            a, b = ref["error"], item["error"]
            if a is not None and b is not None:
                change["fixed"] += int(a > 0.01 >= b)
                change["added"] += int(b > 0.01 >= a)
            if b is None or b > 0.01:
                errors.append(
                    [item["level"], item["step"], item["role"], item["body"], b]
                )
        results[key] = {
            **totals[key],
            **change,
            "all": audit.summary(measures),
            "exceptions": errors,
            "roles": {
                role: audit.summary([r for r in measures if r["role"] == role])
                for role in ROLES.values()
            },
            "h9_goal": next(
                r
                for r in measures
                if r["level"] == H9 and r["step"] == 0 and r["role"] == "goal"
            ),
        }
        print(key, results[key]["all"], dict(totals[key]), change, flush=True)
    assert results["floor_last"]["all"] == baseline["roles"]
    folder.mkdir(parents=True, exist_ok=False)
    panel(folder, examples)
    hashes = {
        str(path): sha(path)
        for path in [
            ROOT / "native.npz",
            ROOT / "floor-last/comparison.json",
            Path("playgrad/engine.py"),
            Path("scripts/sensor_alignment.py"),
            Path("playgrad/kinetix_pixels.py"),
            Path("upstream/Kinetix/kinetix/render/renderer_pixels.py"),
            Path("upstream/NablaEngine/src/nablaengine/sensors/raycore.py"),
        ]
    }
    write(
        folder / "layers.json",
        {
            "sha256": hashes,
            "floor_last_engine_sha256": baseline["engine_py_sha256"],
            "source_layers_rgb_sha256": rgb,
            "different_pixels_vs_ordered_masks": differences,
            "results": results,
            "levels": index,
            "poses": index * 9,
            "device_rerun": False,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
