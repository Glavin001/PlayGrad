"""Write per-item reset measurements and scope notes."""

import sys
from pathlib import Path

from playgrad.files import read


def percent(x):
    return f"{x:.3%}" if x is not None else "unmeasured"


def main(root):
    data = read(root / "landmarks.json")
    ui = data["player"]["2d_ui_crafting"]["ui"]
    n = len(ui["slots"])
    lines = [
        f"""# Reset render diagnostics

[Interactive contact sheet for all 90 tasks](index.html) · [Player-1 preview](player.png) · [Kinetix sample](kinetix.png) · [Measurements](landmarks.json)

The sheet pairs original images on the left with the public viewer on the right. Select an image for its exact resolution. The lower row compares Kinetix’s original RL renderer at 125 × 125 or Player-1 screenshots resized to 96 × 96 with the current PlayGrad RGB path at 96 × 96. The top row uses original full renders and the full viewer canvas. Each Player-1 screenshot is the pinned default GymEnv at seed 42, time zero. Each Kinetix scene is a named reset rendered upstream at 500 × 500 with downscale 1, then separately with its RL downscale. The original world-up array is transposed and flipped to match the viewport. The port uses the same pinned scene.

Changing score, reward and RNG fields left {data["metadata_invariant"]}/90 viewer frames byte-identical. This is a limited check for hidden overlays. One reset cannot establish camera motion, timing, foreground ordering in motion, other layouts, GPU rendering or all required cues. The results leave the rendering criterion open.

## Kinetix role landmarks

These legacy Inspector diagrams remain available separately from the newer [Kinetix native and training cameras](../kinetix-camera/README.md). On the 370 aligned fixtures those cameras matched every upstream 500 × 500 and 125 × 125 RGB frame. The following table still measures the Inspector and its 96 × 96 resize.

The earlier compact renderer lost seven player landmarks. A translucent wheel center and large joint badges covered thin links, and resizing blended small objects into the background. Generic levels now use solid wheels with an orientation line and compact motor colors on public frames. Numbered controls remain in the interactive viewer. The 96 × 96 image uses nearest-neighbor sampling for these levels. Upstream rasterizes its compact image directly at 125 × 125. Different sampling grids still move some thin silhouettes by more than 1%. The dedicated H4 pilot keeps its original rendering.

| Resolution | Role | Both detected / expected | p95 diagonal error | Above 1% |
|---|---|---:|---:|---:|"""
    ]
    for name, m in data["summary"].items():
        for role, row in [("All", m), *m["roles"].items()]:
            lines.append(
                f"| {name} | {role} | {row['both']}/{row['expected']} | {percent(row['p95'])} | {row['outside']} |"
            )
    lines.append("""
The anchor is the centroid of actual role-colored pixels. We use each renderer’s specified RGB palette including upstream half-intensity fixed bodies. Per-channel tolerances are 16 at full size and 32 for lower-resolution images. If several bodies share a role, projected shape bounds expanded by two pixels restrict assignment, with nearest-center resolution of ambiguous pixels. We require four detected pixels per image and retain missing detections separately. This measures one visual cue, not full-body masks or object identities. Missing detections can arise from antialiasing, textures or occlusion. Colors, motor labels and joints differ even where centroids agree. Per-body bounds and pixel counts are in the measurements.

| Level | Full detected | Full p95 | Low detected | Low p95 | Low exceptions |
|---|---:|---:|---:|---:|---|""")
    for level, row in data["kinetix"].items():
        a, b = row["full"]["metrics"], row["low"]["metrics"]
        issues = []
        for anchor in row["low"]["anchors"]:
            if anchor["error"] is None or anchor["error"] > 0.01:
                issues.append(
                    f"{anchor['role']} {anchor['body']} {percent(anchor['error'])}"
                )
        lines.append(
            f"| [{level}](index.html#kinetix/{level}) | {a['both']}/{a['expected']} | {percent(a['p95'])} | {b['both']}/{b['expected']} | {percent(b['p95'])} | {', '.join(issues) or '—'} |"
        )
    probes = read(root / "camera-probes.json")
    extra = read(root / "camera-extra-probes.json")
    panel = []
    for k, name in (
        ("full", "Marker at full size"),
        ("low", "Marker at 96 × 96"),
        ("full_cloth", "Cloth at full size"),
        ("low_cloth", "Cloth at 96 × 96"),
    ):
        for title, group in (("Original panel", probes), ("Additional starts", extra)):
            s = group[k]["summary"]
            panel.append(
                f"| {title} | {name} | {s['original_visible']} | {s['viewer_visible']} | {s['both']} | {percent(s['p95'])} | {s['outside']} | {', '.join(s['disagreements']) or '—'} |"
            )
    lines.append(f"""
## Player-1 visual review

We measured orange or red target centroids in the aim games, mint goal pixels in movement, the upper armor edge in spear duel, the four visible platform coins and crafting click rectangles by slot identity. For crafting, {ui["exact"]}/{n} rectangles matched exactly. The original center activated the corresponding tile in {ui["center_hits"]}/{n} cases. Other landmarks are manually estimated from the contact sheet panels, roughly 291 × 164 pixels. These estimates describe changes in composition and cannot certify a 1% tolerance.

The [spear duel comparison](duel.md) follows charge, thrust, recovery and turning in 48 paired views. The original 2.419% manual head estimate and the new measured armor edge use different landmarks. The charge bar agrees in both image sizes. The opponent edge still exceeds 1% in some views.

The [country driving comparison](drive.md) follows the car through 64 paired views. The road now shows active and upcoming checkpoints. Cyan car paint replaces the manual center estimate for this game. The warm checkpoint paint is harder to isolate at 96 × 96.

The [earlier viewer](player-before-camera.png) hid the movement goal behind a 1.8 m barrier. The collider's visual height is 0.85 m. The viewer now projects solids through game-specific camera rigs and tests depth per pixel. Chase cameras shorten near cover. The drive task follows its sampled road spline. First-person props show reloads, spear charge and attack phase. These are simplified shapes. Lighting, shadows and animation remain approximate. All four archived pixel pilot tasks kept their full and low-resolution reset renders.

### Movement camera and visibility

[Original panel](camera-pairs.png) · [Measurements](camera-probes.json) · [Additional starts](camera-extra-pairs.png) · [Additional measurements](camera-extra-probes.json) · [Before and after](movement.md)

Each panel uses eight resets with the same four 200 ms actions in the original GymEnv and the port. The actions combine movement with pitch and yaw changes. They also turn away and back. Each sample contributes to visibility counts. Centroid errors use the diagonal of the native 822 × 463 viewport, with at least four detected pixels required in each image. The marker detector uses green above 145, exceeding red by over 32 and blue by over 8. This includes bright pixels on the cap and base, whose shading can shift the centroid. A second check looks for the cloth color (122, 203, 185), allowing per-channel deviations of 16 at full size and 32 at 96 × 96.

| Starts | Detector | Native | Viewer | Both | p95 | Above 1% | Visibility disagreements |
|---|---|---:|---:|---:|---:|---:|---|
{chr(10).join(panel)}

The navigation room follows the original 960 × 540 viewport inside the 822 × 463 browser capture. Four subpixel samples per pixel smooth the narrow pole and cloth. Marker shading approximates the directional light and grazing reflections using material colors sampled from the original room. The first panel informed development. Seeds 300–307 were measured after the renderer changes. With flat colors at the old resolution the original panel's marker p95 was 1.428% full and 2.056% compact.

Chromium filters a live canvas differently from a decoded screenshot. Drawing the live movement canvas directly into the compact observation yielded 1.471% marker p95. The movement RGB adapter encodes and decodes a lossless PNG before resizing, matching the Gym screenshot path at the cost of an extra conversion per frame. Only the two movement images changed across 90 reset pairs with the latest geometry update. None of the four archived pixel pilots uses this game. The 16-game policy reads state. Other policies trained on earlier movement RGB inputs may respond differently.

Reduced resolution still loses detail near the screen boundary. The cloth detector can include background pixels when resizing mixes colors. These results leave visual parity open. The tests also move a target behind a house and verify that the public image stays unchanged until the target enters view.

Before correcting the crafting layout, [the viewer](crafting-before.png) matched [0 of 47 rectangles](crafting-before.json). Only four original centers activated the same item. The corrected viewer now shifts the whole station when the book opens. In the [extra probes](crafting-probes.json), all 640 rectangles across 13 original GymEnv views matched, including all four stations, category tabs and filtered recipe slots. The comparison to PlayGrad pointer rules also covered all four layouts, with 2,560 rectangles in 52 views. The earlier compact recipe observation is separate from pointer input. We rerendered all 388 archived recipe frames and matched every RGB digest without retraining.

| ID | Cue | Full diagonal error | Low error | Notes |
|---|---|---:|---:|---|""")
    for game, row in data["player"].items():
        kind = row["method"]
        if kind == "manual":
            cue = row["landmark"]
            full = (
                "≈ " + percent(row["estimated_error"]) if row["viewer"] else "missing"
            )
            low = "—"
        elif kind == "UI rectangles":
            cue = "slot centers p95"
            full = percent(ui["p95"])
            low = "—"
        else:
            cue = {"coin faces":"coin centers p95","mint pixels":"marker centroid","helmet edge":"upper armor edge","car paint":"car paint centroid"}.get(kind,"target centroid")
            full = percent(row["full"]["error"])
            low = percent(row["low"]["error"])
        lines.append(
            f"| [base_{game}](index.html#player1/base_{game}) | {cue} | {full} | {low} | {row['note']} |"
        )
    lines.append("""
## Repeat in Docker

The scripts below expect a prepared checkout with the cached frames from `reference/player.py fixtures` in the Player-1 interpreter. The [capture manifest](capture.json) records all four PNG hashes per task. Use a fresh destination.

    docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run -T --rm dev taskset -c 0-1 bash -ec '
      out=runs/paired-frames
      PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python scripts/render_original.py "$out"
      python scripts/render_viewer.py "$out"
      python scripts/render_metrics.py "$out"
      python scripts/render_craft.py "$out/crafting-probes.json"
      python scripts/render_camera.py "$out"
      python -m scripts.render_duel "$out/duel" --dest "$out"
      python -m scripts.render_drive "$out/drive" --dest "$out"
      python scripts/render_table.py "$out"
      .venv-player/bin/python scripts/render_sheet.py "$out"
    '
""")
    (root / "README.md").write_text("\n".join(lines).rstrip() + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
