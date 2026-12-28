"""Compare archived GPU rays and public Kinetix pixels at the captured GPU poses."""

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write

DEVICE = Path("reports/modal")
DEST = Path("reports/sensor-alignment")
N = 125


def require(ok, label):
    if not ok:
        raise ValueError(label)


def catalog():
    levels = read("reports/device/summary.json")["levels"]
    require(set(levels) == set(read("locks/inventory.json")["kinetix"]), "partial device evidence")
    return levels


def source(name, row):
    path = DEVICE / row["run"]
    directory = path / "levels" / name
    receipt = read(path / "receipt.json")
    require(
        receipt["status"] == "completed" and not receipt["protocol_violation"], "missing receipt"
    )
    for filename in ("family.json", "mixed.png"):
        require(
            sha(directory / filename) == receipt["hashes"][f"levels/{name}/{filename}"],
            "receipt mismatch",
        )
    info = read(directory / "family.json")
    camera = info["camera"]
    require(
        info["level"] == name
        and info["actual_backend"] == "nabla_cuda"
        and info["completed"]
        and camera["sha256"] == row["camera_sha256"] == sha(directory / "mixed.png"),
        "sensor hash",
    )
    trace = info["motion"]["mixed"]["trace"]
    require(
        len(trace) + 1 == camera["frames"] == row["frames"] == 9
        and [r["step"] for r in trace] == list(range(1, 9)),
        "frame timing",
    )
    return directory, info


def poses(name, info):
    from playgrad.physics import load

    scene = load(name)
    state = scene["env_state"]
    moving = [b for b in state["polygon"] + state["circle"] if b["active"] and b["inverse_mass"]]
    trace = info["motion"]["mixed"]["trace"]
    reset = [[*b["position"], b["rotation"], *b["velocity"], b["angular_velocity"]] for b in moving]
    packed = np.array(
        [
            np.concatenate((np.reshape(r["q"], (-1, 3)), np.reshape(r["v"], (-1, 3))), axis=1)
            for r in trace
        ]
    )
    records = np.concatenate([np.asarray(reset)[None], packed]).astype(np.float32)
    require(np.isfinite(records).all(), "invalid pose")
    return np.array([b["id"] for b in moving]), records


def native(out):
    import jax
    import jax.numpy as jnp
    from jax2d.engine import recompute_global_joint_positions
    from kinetix.environment.spaces import PixelObservations
    from kinetix.util.saving import load_from_json_file

    require(jax.default_backend() == "cpu", "CPU only")

    @lru_cache(maxsize=8)
    def compile_camera(fixed, params):
        camera = PixelObservations(params, fixed)

        @jax.jit
        def render(initial, records, ids):
            def unpack(body, x):
                return body.replace(
                    position=x[:, :2],
                    rotation=x[:, 2],
                    velocity=x[:, 3:5],
                    angular_velocity=x[:, 5],
                )

            def fields(body):
                return jnp.column_stack(
                    (body.position, body.rotation, body.velocity, body.angular_velocity)
                )

            before = jnp.concatenate([fields(initial.polygon), fields(initial.circle)])

            def frame(inputs):
                step, values = inputs
                x = before.at[ids].set(values)
                state = initial.replace(
                    polygon=unpack(initial.polygon, x[: fixed.num_polygons]),
                    circle=unpack(initial.circle, x[fixed.num_polygons :]),
                    timestep=step,
                )
                state = jax.lax.cond(
                    step == 0,
                    lambda _: initial,
                    lambda s: recompute_global_joint_positions(s, fixed),
                    state,
                )
                return camera.get_obs(state).image

            return before[ids], jax.lax.map(frame, (jnp.arange(len(records)), records))

        return render

    frames = {}
    for i, (name, row) in enumerate(catalog().items(), 1):
        _, info = source(name, row)
        ids, records = poses(name, info)
        initial, fixed, params = load_from_json_file(name)
        require(
            fixed.downscale == 4
            and tuple(fixed.screen_dim) == (500, 500)
            and params.pixels_per_unit == 100,
            "wrong camera",
        )
        moving = np.r_[
            initial.polygon.active & (initial.polygon.inverse_mass > 0),
            initial.circle.active & (initial.circle.inverse_mass > 0),
        ]
        np.testing.assert_array_equal(np.flatnonzero(moving), ids)
        raw, images = compile_camera(fixed, params)(initial, records, ids)
        np.testing.assert_array_equal(records[0], raw)
        images = np.asarray(images)
        require(
            images.shape == (len(records), N, N, 3) and np.isfinite(images).all(),
            "invalid native pixels",
        )
        frames[name] = np.rint(images.transpose(0, 2, 1, 3)[:, ::-1] * 255).astype(np.uint8)
        frames[name + "-poses"] = records
        if i == 1 or i % 10 == 0:
            print(i, name, compile_camera.cache_info(), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "native.npz", **frames)


def host_cast():
    """Replay only NablaEngine's object kernels for the archived orthographic rays."""
    import ctypes
    import subprocess
    from tempfile import TemporaryDirectory

    from nablaengine.sensors import raycore

    source = raycore.SOURCE
    code = """
    #include <cmath>
    #define __forceinline__ inline
    #define __device__
    #define rsqrtf(x) (1.f/sqrtf(x))
    """
    code += source[source.index("#define TR_MINVAL") : source.index("#ifdef RAY_STATS")]
    code += source[
        source.index("__device__ __forceinline__ float dot3") : source.index("// _ray_triangle")
    ]
    code += source[
        source.index("__device__ __forceinline__ void take") : source.index(
            "// the terrain along the ray"
        )
    ]
    code += """
    extern "C" void cast(const float* objects, int nobj, int batches,
                         const float* points, const float* dirs, int rays, int* ids){
       for(int w=0; w<batches; ++w) for(int r=0;r<rays;++r){
         const float *p=points+3*r, *v=dirs+3*r;
         float best=-1.f,bn[3]={0.f,0.f,0.f};
         int bid=-1;
    """
    # Keep the exact upstream primitive iteration and tie-breaking order.
    code += (
        source[source.index("for (int k = 0; k < S.nobj; k++)") : source.index("if (best > maxd)")]
        .replace("S.nobj", "nobj")
        .replace("S.obj", "objects")
    )
    code += "ids[w*rays+r]=(best>10.f ? -1 : bid); } }"
    with TemporaryDirectory() as temp:
        lib = Path(temp) / "rays.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-ffp-contract=off",
                "-fPIC",
                "-shared",
                "-x",
                "c++",
                "-",
                "-o",
                str(lib),
            ],
            check=True,
            input=code,
            text=True,
        )
        func = ctypes.CDLL(str(lib)).cast
        f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        i = ctypes.c_int
        func.argtypes = [
            f,
            i,
            i,
            f,
            f,
            i,
            np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        ]
        func.restype = None

    def run(pos, rot, off, dirs, *, objects, cone_cs, robot):
        require(
            not robot
            and np.all(np.asarray(rot) == np.eye(3))
            and np.all(np.asarray(pos) == [0, 0, 2]),
            "unexpected transform",
        )
        b, k, size = objects.shape
        require(size == 15 and dirs.shape == off.shape == (N * N, 3), "bad object or ray layout")
        ids = np.empty((b, N * N), dtype=np.int32)
        func(
            np.ascontiguousarray(objects),
            k,
            b,
            np.ascontiguousarray(off + np.float32([0.0, 0.0, 2.0])),
            np.ascontiguousarray(dirs),
            N * N,
            ids,
        )
        return None, ids, None

    return run


def replay(level, poses, cast, *, corrected=False):
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    from nablaengine.sensors import jax_rays

    from playgrad import engine

    require(jax.default_backend() == "cpu", "CPU only")
    # Run the original packing, camera grid, transforms and role palette. Replace
    # device initialization and the CUDA FFI with an in-process CPU raycore call.
    with (
        patch.object(engine, "require_cuda"),
        patch.object(jax_rays, "setup"),
        patch.object(jax_rays, "cast", cast),
    ):
        kwargs = {} if corrected else {"floor_last": False}
        camera = engine.Camera(level.model, level.scene, **kwargs)
        return np.asarray(camera.render(jnp.asarray(poses[:, :, :3].reshape(len(poses), -1))))


def tape(name, row, ids, records, action):
    path = DEVICE / row["scoring"]["run"]
    relative = f"levels/{name}/decisions.npz"
    checksum = sha(path / relative)
    require(checksum == read(path / "receipt.json")["hashes"][relative], "unverified tape")
    with np.load(path / relative) as data:
        step = data["step"]
        stream = data["stream"]
        applied = data["action"]
        before = data["before"][:, ids]
        after = data["poses"][:, -1, ids]
    at_reset = step == 0
    np.testing.assert_array_equal(
        before[at_reset], np.broadcast_to(records[0], before[at_reset].shape)
    )

    def matches(i):
        same = (step == i - 1) & (after == records[i]).all((1, 2))
        return stream[same].tolist()

    return {
        "run": path.name,
        "sha256": checksum,
        "mixed_commands": int((applied == np.float32(action)).all(1).sum()),
        "matching_streams": [stream[at_reset].tolist()]
        + [matches(i) for i in range(1, len(records))],
    }


def observations(level, ids, state, rgb, sensor):
    from scripts.render_metrics import ROLES, assign, pair

    placed = {int(i): x for i, x in zip(ids, state, strict=True)}
    bodies = []
    for body in level.active:
        if body["role"] in ROLES:
            i = body["id"]
            if i in placed:
                body = {**body, "position": placed[i][:2], "rotation": float(placed[i][2])}
            bodies.append(body)
    source = assign(bodies, rgb, True)
    ray = assign(bodies, sensor, False)
    return [
        pair(source[b["id"]], ray[b["id"]], N, N, body=b["id"], role=ROLES[b["role"]])
        for b in bodies
    ]


def summary(anchors):
    from scripts.render_metrics import score_pairs

    stats = score_pairs(anchors)
    stats["sensor_visible"] = stats.pop("viewer_visible")
    stats["visibility_disagreements"] = sum(
        (a["original"]["pixels"] >= 4) != (a["port"]["pixels"] >= 4) for a in anchors
    )
    return stats


def save_landmarks(dest, rows):
    import csv

    with (dest / "landmarks.csv").open("w", newline="") as handle:
        out = csv.writer(handle, lineterminator="\n")
        out.writerow(
            (
                "level",
                "step",
                "role",
                "body",
                "native_pixels",
                "native_x",
                "native_y",
                "ray_pixels",
                "ray_x",
                "ray_y",
                "fraction_diagonal",
            )
        )
        for name, t, a in rows:
            one, two = a["original"], a["port"]
            out.writerow(
                (
                    name,
                    t,
                    a["role"],
                    a["body"],
                    one["pixels"],
                    *(one["center"] or [None, None]),
                    two["pixels"],
                    *(two["center"] or [None, None]),
                    a["error"],
                )
            )


def examples(dest, images, *, ray_label="NablaEngine rays"):
    """Pair the unmodified 125 x 125 panels at selected, documented times."""
    from PIL import Image, ImageDraw, ImageFont

    chosen = [
        ("l/h6_lorry", 0),
        ("s/h9_explode_then_thrust_over", 8),
        ("l/mjc_half_cheetah", 6),
        ("m/arm_left", 1),
        ("s/h4_thrust_aim", 8),
        ("s/h2_one_wheel_car", 8),
    ]
    sheet = Image.new("RGB", (1008, 482), "#111d29")
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (22, 15),
        "Kinetix    /    same-pose comparison",
        font=ImageFont.load_default(size=24),
        fill="#eff8ff",
    )
    font = ImageFont.load_default(size=15)
    for i, (name, step) in enumerate(chosen):
        x, y = 22 + 330 * (i % 3), 58 + 207 * (i // 3)
        draw.text((x, y), f"{name}    ·    {step}", font=font, fill="#eff8ff")
        for j, label in enumerate(("Original 2D", ray_label)):
            px = x + 145 * j
            sheet.paste(Image.fromarray(images[name][j][step]), (px, y + 25))
            draw.text((px, y + 156), label, font=font, fill="#9fdad8")
    sheet.save(dest / "examples.png")


def compare(dest):
    import hashlib

    from PIL import Image

    from playgrad.families import digest
    from playgrad.levels import Level
    from scripts.render_metrics import ROLES

    cast = host_cast()
    originals = read("reports/kinetix-camera/measurements.json")["records"]
    results = {}
    all_anchors = []
    details = []
    roles = []
    pictures = {}
    with np.load(dest / "native.npz") as images:
        for i, (name, row) in enumerate(catalog().items(), 1):
            folder, info = source(name, row)
            level = Level(name)
            require(info["model"]["xml_sha256"] == digest(level.xml), "model drift")
            ids, records = poses(name, info)
            np.testing.assert_array_equal(ids, list(level.slots))
            np.testing.assert_array_equal(records, images[name + "-poses"])
            reference = images[name]
            require(
                hashlib.sha256(reference[0].tobytes()).hexdigest()
                == originals[name]["reset"]["training"]["original_sha256"],
                "reset image drift",
            )
            with Image.open(folder / "mixed.png") as strip:
                require(strip.size == (N * len(records), N), "unexpected strip dimensions")
                gpu = np.stack(np.split(np.asarray(strip.convert("RGB")), len(records), axis=1))
            host = replay(level, records, cast)
            pictures[name] = (reference, gpu)
            errors = np.array([np.any(gpu != x, axis=-1).sum((1, 2)) for x in host])
            action = info["actions"]["mixed"]
            aligned = tape(name, row, ids, records, action)
            level_anchors = []
            frames = []
            for t, state in enumerate(records):
                anchors = observations(level, ids, state, reference[t], gpu[t])
                level_anchors.extend(anchors)
                for a in anchors:
                    roles.append((name, t, a))
                    if a["error"] is None or a["error"] > 0.01:
                        details.append({"level": name, "step": t, **a})
                frames.append(
                    {
                        "step": t,
                        "seconds": t * level.fixed["frame_skip"] * level.params["dt"],
                        "ray_pixel_errors": int(errors[t, t]),
                        "best_matching_steps": np.flatnonzero(
                            errors[t] == errors[t].min()
                        ).tolist(),
                    }
                )
                all_anchors.append(anchors)
            results[name] = {
                "run": folder.parents[2].name,
                "family": sha(folder / "family.json"),
                "strip": info["camera"]["sha256"],
                "tape": aligned,
                "mixed": action,
                "frames": frames,
                "roles": summary(level_anchors),
            }
            if i == 1 or i % 10 == 0:
                print(
                    i,
                    name,
                    "host differing pixels",
                    np.trace(errors),
                    "outside",
                    results[name]["roles"]["outside"],
                    flush=True,
                )
    every = [a for group in all_anchors for a in group]
    save_landmarks(dest, roles)
    examples(dest, pictures)
    frames = [f for row in results.values() for f in row["frames"]]
    total = {
        "levels": len(results),
        "frames": len(frames),
        "roles": summary(every),
        "by_role": {
            role: summary([a for a in every if a["role"] == role]) for role in ROLES.values()
        },
        "by_step": [summary([a for group in all_anchors[t::9] for a in group]) for t in range(9)],
        "ray_exact": sum(f["ray_pixel_errors"] == 0 for f in frames),
        "ray_differing_pixels": sum(f["ray_pixel_errors"] for f in frames),
        "nearest_matches": sum(f["step"] in f["best_matching_steps"] for f in frames),
        "unique_nearest_matches": sum([f["step"]] == f["best_matching_steps"] for f in frames),
        "same_pose_as_tape": sum(
            bool(ids) for r in results.values() for ids in r["tape"]["matching_streams"]
        ),
        "mixed_commands_on_tape": sum(r["tape"]["mixed_commands"] for r in results.values()),
    }
    write(
        dest / "alignment.json",
        {
            "summary": total,
            "levels": results,
            "exceptions": details,
            "native_sha256": sha(dest / "native.npz"),
        },
    )
    print(total, flush=True)


def correction(dest):
    """Run a separately labelled paired CPU check of the new default on the same poses."""
    from collections import Counter

    from PIL import Image

    from playgrad.levels import Level
    from scripts.render_metrics import ROLES

    camera = host_cast()
    archive = read(dest / "alignment.json")
    require(archive["native_sha256"] == sha(dest / "native.npz"), "wrong native record")
    changed = {}
    paired = Counter()
    sources = {}
    cues = []
    images = {}
    exceptions = []
    folder = dest / "floor-last"
    folder.mkdir(parents=True, exist_ok=True)
    with np.load(dest / "native.npz") as inputs:
        for name, row in catalog().items():
            path, info = source(name, row)
            run = row["run"]
            sources[run] = read(DEVICE / run / "reservation.json")["plan"]["files"][
                "playgrad/engine.py"
            ]
            level = Level(name)
            ids, records = poses(name, info)
            np.testing.assert_array_equal(records, inputs[name + "-poses"])
            native = inputs[name]
            with Image.open(path / "mixed.png") as png:
                gpu = np.stack(np.split(np.asarray(png.convert("RGB")), len(records), axis=1))
            before = replay(level, records, camera)
            np.testing.assert_array_equal(before, gpu, err_msg=name)
            after = replay(level, records, camera, corrected=True)
            images[name] = (native, after)
            delta = (after != before).any(-1).sum((1, 2))
            if delta.any():
                changed[name] = delta.tolist()
            for step, state in enumerate(records):
                old = observations(level, ids, state, native[step], before[step])
                new = observations(level, ids, state, native[step], after[step])
                for b, a in zip(old, new, strict=True):
                    require(
                        a["body"] == b["body"] and a["original"] == b["original"],
                        "unpaired landmark",
                    )
                    x, y = b["error"], a["error"]
                    if x is None or y is None:
                        paired[
                            "missing_both" if x is y else "lost" if y is None else "recovered"
                        ] += 1
                    else:
                        paired["larger" if y > x else "smaller" if y < x else "same"] += 1
                        paired["new_outside"] += int(x <= 0.01 < y)
                        paired["new_inside"] += int(y <= 0.01 < x)
                    cues.append((name, step, a))
                    if a["error"] is None or a["error"] > 0.01:
                        exceptions.append({"level": name, "step": step, **a})
    examples(folder, images, ray_label="CPU raycore")
    save_landmarks(folder, cues)
    points = [c[2] for c in cues]
    report = {
        "engine_py_sha256": sha("playgrad/engine.py"),
        "archived_engine_py_sha256": sources,
        "source": sha(dest / "alignment.json"),
        "levels": len(images),
        "archived_exact": sum(len(r["frames"]) for r in archive["levels"].values()),
        "roles": summary(points),
        "paired_errors": paired,
        "by_role": {
            role: summary([a for a in points if a["role"] == role]) for role in ROLES.values()
        },
        "changed_pixels_from_archive": changed,
        "exceptions": exceptions,
        "backend": "raycore_cpu",
        "gpu_verified": False,
    }
    write(folder / "comparison.json", report)
    print(report["roles"], changed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native", action="store_true")
    mode.add_argument("--corrected", action="store_true")
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    (native if args.native else correction if args.corrected else compare)(args.out)
