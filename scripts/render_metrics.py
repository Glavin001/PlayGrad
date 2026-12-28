"""Static reset evidence. No aggregate flag here certifies a renderer."""

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from playgrad.files import read, sha, write
from playgrad.physics import load

ROLES = {1: "player", 2: "goal", 3: "hazard"}
ORIGINAL = {1: [0, 204, 0], 2: [0, 102, 204], 3: [255, 102, 102]}
PORT = {1: [50, 203, 148], 2: [78, 154, 255], 3: [255, 101, 94]}

# Manual annotations on the two 290.5 x 163.5 image panels in player.png.
# Coordinates are local to the panel, not positions projected from game state.
# Use these for triage only. Different silhouettes prevent exact vertex matches.
PICKS = {
    "2d_aim_arena": (
        "leftmost enemy",
        (57, 96),
        (57, 95),
        "Red vehicle replaced by a bullseye.",
    ),
    "2d_arcade_planar": (
        "controlled sprite",
        (145, 81),
        (145, 82),
        "Obstacle sprites are absent from the simplified floor.",
    ),
    "2d_drive_lane_collect": (
        "car",
        (145, 144),
        (145, 144),
        "Road edges, surrounding scenery and HUD differ.",
    ),
    "2d_drive_planar_wasd": (
        "car",
        (257, 86),
        (257, 86),
        "Route follows the reference. Trees and map overlay are absent.",
    ),
    "3d_combat_arena": (
        "near patrol torso",
        (178, 70),
        (178, 71),
        "Rifle geometry and patrol detail differ.",
    ),
    "3d_drive_lane": (
        "car",
        (145, 124),
        (145, 124),
        "Nearest coin aligns visually. Roadside objects and shadows are absent.",
    ),
    "3d_duel_precision": (
        "opponent head",
        (163, 87),
        (163, 88),
        "Sword pose, armor details and room geometry differ.",
    ),
    "3d_melee_arena": (
        "player torso",
        (125, 92),
        (125, 95),
        "Shoulder perspective retained. Poses and shadows differ.",
    ),
    "3d_navigate_chase": (
        "player head",
        (145, 88),
        (145, 87),
        "House colliders lack pitched roofs. Avatar proportions differ.",
    ),
}


def arr(path):
    return np.asarray(Image.open(path).convert("RGB"))


def distance(a, b, w, h):
    return float(np.linalg.norm((np.asarray(a) - b) * [w, h]) / math.hypot(w, h))


def foreground(rgb, color, tolerance):
    center = np.int16(color)
    return np.all(
        (rgb >= np.maximum(0, center - tolerance)) & (rgb <= center + tolerance), axis=2
    )


def stats(x, y):
    if not len(x):
        return {"pixels": 0, "center": None}
    return {
        "pixels": len(x),
        "center": [float(x.mean()), float(y.mean())],
        "bounds": [float(x.min()), float(y.min()), float(x.max()), float(y.max())],
    }


def assign(bodies, rgb, native):
    # Measure actual pixels in the known native and viewer role palettes.
    # Geometry is used only to associate pixels with a body when that
    # role repeats. Equal-role ambiguous pixels go to the nearest center.
    h, w, _ = rgb.shape
    result = {}
    for role in ROLES:
        items = [b for b in bodies if b["role"] == role]
        if not items:
            continue
        color = np.array((ORIGINAL if native else PORT)[role])
        tolerance = 16 if w == 500 else 32
        mask = foreground(rgb, color, tolerance)
        if native:
            mask |= foreground(rgb, color / 2, tolerance)
        y, x = np.nonzero(mask)
        x = (x + 0.5) / w
        y = (y + 0.5) / h
        d = []
        for body in items:
            px, py = body["position"]
            # Canvas and native renderer use 100 pixels per world unit.
            dx, dy = x * 5 - px, (1 - y) * 5 - py
            cost = dx * dx + dy * dy
            if len(items) > 1:
                margin = 10 / w
                if body.get("n_vertices", 0) >= 3:
                    a = body["rotation"]
                    u = dx * math.cos(a) + dy * math.sin(a)
                    v = dy * math.cos(a) - dx * math.sin(a)
                    verts = np.array(body["vertices"][: body["n_vertices"]])
                    edge = np.roll(verts, -1, axis=0) - verts
                    side = (u[:, None] - verts[:, 0]) * edge[:, 1] - (
                        v[:, None] - verts[:, 1]
                    ) * edge[:, 0]
                    tol = margin * np.linalg.norm(edge, axis=1)
                    inside = np.all(side >= -tol, 1) | np.all(side <= tol, 1)
                else:
                    inside = cost <= (body["radius"] + margin) ** 2
                cost = np.where(inside, cost, np.inf)
            d.append(cost)
        d = np.asarray(d)
        for j, body in enumerate(items):
            keep = (np.argmin(d, axis=0) == j) & np.isfinite(d[j])
            result[body["id"]] = stats(x[keep], y[keep])
    return result


def score_pairs(group):
    errors = [r["error"] for r in group if r["error"] is not None]
    return {
        "expected": len(group),
        "both": len(errors),
        "original_visible": sum(r["original"]["pixels"] >= 4 for r in group),
        "viewer_visible": sum(r["port"]["pixels"] >= 4 for r in group),
        "p95": float(np.percentile(errors, 95)) if errors else None,
        "outside": sum(e > 0.01 for e in errors),
    }


def pair(a, b, w, h, **meta):
    error = (
        distance(a["center"], b["center"], w, h)
        if min(a["pixels"], b["pixels"]) >= 4
        else None
    )
    return {"original": a, "port": b, "error": error, **meta}


def kinetix(level, imgs):
    scene = load(level)
    s = scene["env_state"]
    assert scene["env_params"]["pixels_per_unit"] == 100
    bodies = [
        b for b in s["polygon"] + s["circle"] if b["active"] and b["role"] in ROLES
    ]
    groups = {}
    for label, orig, viewer in [
        ("full", "native", "viewer"),
        ("low", "rl", "training"),
    ]:
        one = assign(bodies, imgs[orig], True)
        two = assign(bodies, imgs[viewer], False)
        details = [
            pair(one[b["id"]], two[b["id"]], 1, 1, role=ROLES[b["role"]], body=b["id"])
            for b in bodies
        ]
        groups[label] = {"metrics": score_pairs(details), "anchors": details}
    return groups


def ui(root):
    source = read("fixtures/player.json")["base_2d_ui_crafting"][0]["game"]["entities"]
    rects = read(root / "ui.json")
    target = {(r["kind"], r["index"]): r for r in rects}
    rows = []
    size = np.array([1280, 720])
    for slot in source:
        key = slot["type"], slot.get("index", 0)
        a = target.get(key)
        if not a:
            rows.append({"kind": key[0], "index": key[1], "missing": True})
            continue
        native = [slot[k] for k in ("x", "y", "width", "height")]
        local = [a[k] for k in ("x", "y", "w", "h")]
        orig = (np.array(native[:2]) + np.array(native[2:]) / 2) / size
        port = (np.array(local[:2]) + np.array(local[2:]) / 2) / size
        center = orig * size
        hit = all(local[k] <= center[k] < local[k] + local[k + 2] for k in (0, 1))
        rows.append(
            {
                "kind": key[0],
                "index": key[1],
                "native": native,
                "viewer": local,
                "error": distance(orig, port, *size),
                "center_hit": hit,
                "exact": native == local,
            }
        )
    return {
        "slots": rows,
        "exact": sum(r.get("exact", False) for r in rows),
        "center_hits": sum(r.get("center_hit", False) for r in rows),
        "p95": float(np.percentile([r["error"] for r in rows if "error" in r], 95)),
    }


def aim_target(rgb, is3d):
    r, g, b = rgb.astype(float).transpose(2, 0, 1)
    mask = (r > 150) & (r - g > 55) & (r - b > 65)
    if is3d:
        # Remove floor props. The reference target is above the horizontal axis.
        mask[int(0.5 * len(rgb)) :] = False
    y, x = np.nonzero(mask)
    return stats((x + 0.5) / rgb.shape[1], (y + 0.5) / rgb.shape[0])


def flag(rgb):
    """Identify the default mint goal marker, including visible cap and base."""
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    y, x = np.nonzero((g - r > 32) & (g - b > 8) & (g > 145))
    return stats((x + 0.5) / rgb.shape[1], (y + 0.5) / rgb.shape[0])


def helmet(rgb):
    """Top edge of a blue-gray helmet, including its colored crest.

    Reject thin vertical sword and spear glints. Partial views can
    instead detect a shoulder or fail to provide four pixels.
    """
    h, w, _ = rgb.shape
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    steel = (b - g >= 10) & (b - r >= 15) & (g < 140) & (np.abs(g - r) < 25)
    crest = ((b - g > 40) | (r - g > 70)) & (g < 100) & (b > 40)
    mask = steel | crest
    for row in np.flatnonzero(mask.sum(axis=1) >= 0.045 * w):
        edges = np.flatnonzero(np.diff(mask[row], prepend=False, append=False))
        for left, right in edges.reshape(-1, 2):
            if 0.045 * w <= right - left <= 0.16 * w and steel[row, left:right].any():
                # Pool adjacent scan lines for a slightly tilted edge.
                strip = mask[row:row + round(h * 0.015)]
                border = np.flatnonzero(np.diff(strip.any(0), prepend=False, append=False))
                start, stop = next((a, b) for a, b in border.reshape(-1, 2) if a <= left < b)
                x = np.arange(start, stop)
                y = row + np.argmax(strip[:, x], axis=0)
                return stats((x + 0.5) / w, (y + 0.5) / h)
    return stats([], [])


def platform_coins(rgb):
    """Orange coin faces against the platforms on the aligned seed-42 reset."""
    r,g,b = rgb.astype(np.int16).transpose(2,0,1)
    mask = (r>160) & (g>94) & (g-b>74) & (r-g>18)
    # Split by blank columns. All four visible coins are horizontally disjoint.
    columns = np.flatnonzero(mask.any(axis=0))
    components = []
    for group in np.split(columns, np.flatnonzero(np.diff(columns)>1)+1):
        if len(group):
            y,x = np.nonzero(mask[:,group])
            # Exclude smaller orange details on the runner's boots. At 96 px,
            # require two face pixels. This detector is specific to the reset.
            if len(x) >= mask.size/8000:
                components.append(stats((group[x]+.5)/rgb.shape[1],(y+.5)/rgb.shape[0]))
    return components


def car_paint(rgb):
    """Cyan paint in the chase camera's central vehicle region."""
    h, w = rgb.shape[:2]
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    y, x = np.nonzero((g - r > 35) & (b - r > 42) & (g > 130))
    u, v = (x + 0.5) / w, (y + 0.5) / h
    keep = (abs(u - 0.5) < 0.1) & (v > 0.45) & (v < 0.8)
    return stats(u[keep], v[keep])


def gate_stripe(rgb):
    """Warm active-gate paint. Thin centerline dashes can also enter this mask."""
    h, w = rgb.shape[:2]
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    y, x = np.nonzero((r > 215) & (g > 205) & (b > 145) & (r - b > 25))
    return stats((x + 0.5) / w, (y + 0.5) / h)


def transverse_paint(rgb):
    """Longest connected horizontal warm stripe, independent of world geometry."""
    from scipy.ndimage import find_objects, label

    h, w = rgb.shape[:2]
    r, g, b = rgb.astype(np.int16).transpose(2, 0, 1)
    # At 96x96 the subpixel stripe is blended with dark asphalt. Measure
    # local contrast against the road immediately above and below as well.
    if w == 96:
        peak = (r - np.maximum(np.roll(r, 2, axis=0), np.roll(r, -2, axis=0))) > 20
        warm = (r > 110) & (r > b) & peak
    else:
        warm = (r > 215) & (g > 205) & (b > 145) & (r - b > 25)
    groups, _ = label(warm, structure=np.ones((3, 3)))
    best = 0, None
    for index, (rows, cols) in enumerate(find_objects(groups), 1):
        width = cols.stop - cols.start
        if width > max(best[0], 0.05 * w, 2 * (rows.stop - rows.start)):
            best = width, index
    if best[1] is None:
        return stats([], [])
    y, x = np.nonzero(groups == best[1])
    return stats((x + 0.5) / w, (y + 0.5) / h)


def player(game, imgs, root):
    if game == "3d_drive":
        return {
            "method": "car paint",
            "note": "The checkpoint stripes and rails follow the road. Car meshes, lighting and scenery differ.",
            "full": pair(car_paint(imgs["native"]), car_paint(imgs["viewer"]), 822, 463),
            "low": pair(car_paint(imgs["rl"]), car_paint(imgs["training"]), 822, 463),
        }
    if game == "3d_duel":
        return {
            "method": "helmet edge",
            "note": "Visible edge of the helmet and blade. Hand and attack meshes remain approximate.",
            "full": pair(helmet(imgs["native"]), helmet(imgs["viewer"]), 822, 463),
            "low": pair(helmet(imgs["rl"]), helmet(imgs["training"]), 822, 463),
        }
    if game=="2d_platform":
        result=dict(method="coin faces",note="The 512-unit camera follows 220 units behind the runner. Coin masks require 1/8000 of the image area. Terrain art differs.")
        for key,a,b in (("full","native","viewer"),("low","rl","training")):
            left,right=platform_coins(imgs[a]),platform_coins(imgs[b])
            result[key]=dict(native=left,viewer=right)
            if len(left)==len(right)==4:
                errors=[distance(x["center"],y["center"],822,463) for x,y in zip(left,right,strict=True)]
                result[key].update(errors=errors,error=float(np.percentile(errors,95)))
            else:
                result[key]["error"]=None
        return result
    if game == "3d_movement":
        return {
            "method": "mint pixels",
            "note": "The flag is visible above cover. Pole and base meshes are simplified.",
            "full": pair(flag(imgs["native"]), flag(imgs["viewer"]), 822, 463),
            "low": pair(flag(imgs["rl"]), flag(imgs["training"]), 822, 463),
        }
    if game == "2d_ui_crafting":
        return {
            "method": "UI rectangles",
            "ui": ui(root),
            "note": "Slot regions match on reset. The viewer uses text labels in place of item icons.",
        }
    if game in ("2d_aim", "3d_aim"):
        result = {
            "method": "target pixels",
            "note": "Target appearance and background differ.",
        }
        for key, a, b in (("full", "native", "viewer"), ("low", "rl", "training")):
            orig = aim_target(imgs[a], game.startswith("3d"))
            port = aim_target(imgs[b], game.startswith("3d"))
            result[key] = pair(orig, port, 822, 463)
        return result
    cue, a, b, note = PICKS[game]
    return {
        "method": "manual",
        "landmark": cue,
        "original": a,
        "viewer": b,
        "estimated_error": math.dist(a, b) / math.hypot(290.5, 163.5) if b else None,
        "note": note,
    }


def main(root):
    index = read(root / "capture.json")
    kin, players = {}, {}
    for task, record in index.items():
        imgs = {}
        for key, digest in record["sha256"].items():
            path = root / key / (task + ".png")
            assert sha(path) == digest
            imgs[key] = arr(path)
        if task.startswith("kinetix/"):
            level = task.removeprefix("kinetix/")
            kin[level] = kinetix(level, imgs)
        else:
            game = task.removeprefix("player1/base_")
            players[game] = player(game, imgs, root)
    summary = {}
    for k in ("full", "low"):
        all_rows = [r for level in kin.values() for r in level[k]["anchors"]]
        summary[k] = {
            **score_pairs(all_rows),
            "roles": {
                role: score_pairs([r for r in all_rows if r["role"] == role])
                for role in ROLES.values()
            },
        }
    report = {
        "kinetix": kin,
        "player": players,
        "summary": summary,
        "metadata_invariant": sum(r["metadata_invariant"] for r in index.values()),
    }
    print(summary)
    write(root / "landmarks.json", report)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
