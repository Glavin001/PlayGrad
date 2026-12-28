"""Measure aligned Kinetix RGB, unit-range observation fields, visibility and frame timing."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from playgrad.files import read, sha, write
from playgrad.kinetix_pixels import ASSETS, Camera
from playgrad.physics import load
from scripts.render_metrics import ROLES, assign, pair, score_pairs

CASES = ("reset", "step1", "step8", "overlap", "clip")
RESOLUTIONS = ("full", "training")
SAMPLES = {
    "s/h4_thrust_aim": "step8",
    "l/car_launch": "step8",
    "l/hard_cartpole_thrust": "clip",
    "l/hard_cartpole_wheels": "overlap",
    "l/mjc_hopper": "step1",
}


def display(image):
    return np.rint(image.transpose(1, 0, 2)[::-1] * 255).astype(np.uint8)


def difference(a, b):
    different = np.any(a != b, axis=2)
    y, x = np.where(different)
    result = {"different_pixels": int(different.sum()), "original_sha256": sha256(a.tobytes()).hexdigest()}
    if len(x):
        result["camera_sha256"] = sha256(b.tobytes()).hexdigest()
        result["difference_bounds"] = [int(x.min()), int(y.min()), int(x.max()), int(y.max())]
    return result


def summaries(rows):
    failures = [r for r in rows if r["different_pixels"]]
    anchors = [a for r in rows for a in r["anchors"]]
    return {
        "cases": len(rows),
        "identical": len(rows) - len(failures),
        "different_pixels": sum(r["different_pixels"] for r in failures),
        "failures": [r["name"] for r in failures],
        "visibility_disagreements": sum(
            (p["original"]["pixels"] >= 4) != (p["port"]["pixels"] >= 4) for p in anchors
        ),
        "roles": score_pairs(anchors),
    }


def state_from(probe, camera):
    return {
        "step": int(probe["step"]),
        "q": probe["pose"][camera.slots].ravel(),
        "v": probe["velocity"][camera.slots].ravel(),
    }


def panels(source, dest):
    levels = read("locks/inventory.json")["kinetix"]
    dest.mkdir(parents=True, exist_ok=True)
    title = ImageFont.load_default(size=18)
    font = ImageFont.load_default(size=13)
    sheet = Image.new("RGB", (1360, 68 + ((len(levels) + 3) // 4) * 171), "#142535")
    detail = Image.new("RGB", (1320, 70 + len(SAMPLES) * 548), "#142535")
    pen, caption = ImageDraw.Draw(sheet), ImageDraw.Draw(detail)
    pen.text((16, 13), "Kinetix training RGB   /   Decision 8", fill="white", font=title)
    pen.text(
        (16, 40),
        "Each pair shows original Kinetix on the left and PlayGrad on the right. Both images are 125 × 125.",
        fill="#cae1eb",
        font=font,
    )
    caption.text((16, 16), "Original Kinetix", font=title)
    caption.text((536, 16), "PlayGrad", font=title)
    caption.text((1050, 16), "Training images", font=title)
    fields = defaultdict(dict)
    collected = defaultdict(list)
    records, archive = {}, {}
    for i, level in enumerate(levels):
        scene = load(level)
        full, low = Camera(scene, downscale=1), Camera(scene)
        records[level] = {}
        for case in CASES:
            with np.load(source / level / f"{case}.npz", allow_pickle=False) as probe:
                raw = {k: probe[k] for k in probe.files}
            state = state_from(raw, full)
            q, v = state["q"], state["v"]
            image = low.observation(state)
            prefix = f"{level}/{case}/"
            archive.update({prefix + k: val for k, val in raw.items()})
            pairs = {
                "full": (raw["rgb"], full.rgb(state)),
                "training": (display(raw["image"]), display(image["image"])),
            }
            row = records[level][case] = {
                "timestamp_s": image["timestamp_s"],
                "time_error_s": abs(float(raw["seconds"]) - image["timestamp_s"]),
                "image_max_error": float(abs(raw["image"] - image["image"]).max()),
                "global_info_max_error": float(abs(raw["global_info"] - image["global_info"]).max()),
            }
            if case == "reset":
                np.testing.assert_array_equal(q, full.poses[full.slots].ravel())
                np.testing.assert_array_equal(
                    v,
                    np.float32(
                        [
                            [*full.bodies[j]["velocity"], full.bodies[j]["angular_velocity"]]
                            for j in full.slots
                        ]
                    ).ravel(),
                )
            named = [
                dict(body, position=pose[:2], rotation=pose[2])
                for pose, body in zip(raw["pose"], full.bodies, strict=True)
                if body["active"] and body["role"] in ROLES
            ]
            for label, (a, b) in pairs.items():
                delta = row[label] = difference(a, b)
                # A pixel-identical pair has identical masks. Apply the same
                # detector separately wherever even one pixel differs.
                one = assign(named, a, True)
                two = assign(named, b, True) if delta["different_pixels"] else one
                anchors = [pair(one[k], two[k], 1, 1, body=k) for k in one]
                collected[label].append({**delta, "name": prefix[:-1], "anchors": anchors})
                delta["visible_ids"] = [k for k in one if one[k]["pixels"] >= 4]
                if any(a["original"] != a["port"] for a in anchors):
                    delta["changed_roles"] = [a for a in anchors if a["original"] != a["port"]]
            if case == "step8":
                x, y = 16 + 340 * (i % 4), 68 + 171 * (i // 4)
                pen.text((x, y), level, fill="#e5f3ff", font=font)
                for j, picture in enumerate(pairs["training"]):
                    sheet.paste(Image.fromarray(picture), (x + 131 * j, y + 22))
            if SAMPLES.get(level) == case:
                y = 60 + 548 * list(SAMPLES).index(level)
                caption.text(
                    (16, y),
                    f"{level}   /   {case}   ·   {row['full']['different_pixels']} changed full-size pixels",
                    fill="#c0def4",
                    font=font,
                )
                for j, picture in enumerate(pairs["full"]):
                    detail.paste(Image.fromarray(picture), (16 + 520 * j, y + 22))
                    detail.paste(Image.fromarray(pairs["training"][j]), (1050 + 131 * j, y + 22))
                    if row["full"]["different_pixels"]:
                        bound = row["full"]["difference_bounds"]
                        crop = Image.fromarray(picture).crop(
                            (bound[0] - 6, bound[1] - 6, bound[0] + 12, bound[1] + 12)
                        )
                        detail.paste(
                            crop.resize((126, 126), Image.Resampling.NEAREST), (1050 + 131 * j, y + 215)
                        )
                        caption.text((1050, y + 191), "Joint marker at 7× zoom", fill="#ffcd7c", font=font)
    sheet.save(dest / "contact.png")
    detail.save(dest / "detail.png")
    np.savez_compressed(dest / "probes.npz", **archive)
    for label, rows in collected.items():
        fields[label]["all"] = summaries(rows)
        for case in CASES:
            fields[label][case] = summaries([r for r in rows if r["name"].endswith("/" + case)])
    inputs = [
        Path("locks/sources.txt"),
        Path("locks/inventory.json"),
        Path("reference/kinetix_pixels.py"),
        Path("scripts/kinetix_camera.py"),
        Path("playgrad/kinetix_pixels.py"),
        *[ASSETS / (k + ".png") for k in ("rjoint", "fjoint", "thruster")],
    ]
    report = {
        "summary": fields,
        "records": records,
        "probes_sha256": sha(dest / "probes.npz"),
        "inputs": {str(p.resolve().relative_to(Path.cwd())): sha(p) for p in inputs},
    }
    for key in ("image_max_error", "global_info_max_error", "time_error_s"):
        report[key] = max(frame[key] for level in records.values() for frame in level.values())
        print(key, report[key])
    write(dest / "measurements.json", report)
    for label in RESOLUTIONS:
        print(label, fields[label]["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    panels(args.source, args.destination)
