"""Read the numbers behind the Kinetix paper's per-level PPO plots (Appendix I). The plots are vector graphics, so this is exact, not a reading by eye.

python -I scripts/paper_curves.py FOLDER [--out docs/paper-ppo.json]
FOLDER holds overfit_S.pdf, overfit_M.pdf and overfit_L.pdf from images/plots/ of the source of arXiv 2410.23208v2 (https://arxiv.org/e-print/2410.23208v2).
"Tabula rasa": PPO from scratch on one level, 100M interactions, mean solve rate and standard error over five seeds.
"""
import argparse
import json
from pathlib import Path
import re

import pdfplumber
from pypdf import PdfReader

COLORS = {"0.12": "scratch", "1.00": "finetuned"}
EVERY = 10 * 2048 * 256  # an evaluation every 10 updates, 2,048 games of 256 decisions
# Matched by comparing the paper's picture of each level with a rendering of each v0.1.0 level file: one to one, best match always the closest name
NAMES = {
    "S-Car-One-Wheel": "s/h2_one_wheel_car", "S-Spin-Fall": "s/h5_rotate_fall", "S-Thruster-Aim": "s/h4_thrust_aim", "S-Thruster-Over": "s/h1_thrust_over_ball",
    "S-Thruster-Point": "s/h3_point_the_thruster", "S-Thruster-Up": "s/h0_weak_thrust", "S-Thruster-Wait": "s/h9_explode_then_thrust_over", "S-Unicycle-Balance":
    "s/h8_unicycle_balance", "S-Unicycle-Left": "s/h7_unicycle_left", "S-Unicycle-Right": "s/h6_unicycle_right", "M-Arm-Hard": "m/arm_hard", "M-Arm-Left": "m/arm_left",
    "M-Arm-Right": "m/arm_right", "M-Arm-Up": "m/arm_up", "M-Car-Flip": "m/h7_car_flip", "M-Car-Left-Easy": "m/h1_car_left", "M-Car-Right-Easy": "m/h2_car_right",
    "M-Car-Thrust": "m/h3_car_thrust", "M-Catapult": "m/h5_angry_birds", "M-Contraption-Move": "m/h8_weird_vehicle", "M-Flinger": "m/h9_spin_the_right_way",
    "M-Thrust-Circle-Over": "m/h6_thrust_over", "M-Thrust-Control": "m/h4_thrust_the_needle", "M-Thruster-Block": "m/h14_thrustblock", "M-Thruster-Control-Left":
    "m/h17_thrustcontrol_left", "M-Thruster-Control-Right": "m/h16_thrustcontrol_right", "M-Thruster-Fall-Left": "m/h12_thrustfall_left", "M-Thruster-Fall-Right":
    "m/h13_thrustfall_right", "M-Thruster-Shoot": "m/h15_thrustshoot", "M-Thruster-Top-Left": "m/h11_thrust_left_easy", "M-Thruster-Top-Left-Easy":
    "m/h19_thrust_left_very_easy", "M-Thruster-Top-Right": "m/h10_thrust_right_easy", "M-Thruster-Top-Right-Easy": "m/h18_thrust_right_very_easy", "M-Unicycle":
    "m/h0_unicycle", "L-Beam-Balance": "l/hard_beam_balance", "L-Car-Launch": "l/car_launch", "L-Car-Left-Easy": "l/h1_car_left", "L-Car-One-Wheel-Left":
    "l/h10_morph_direction_2", "L-Car-Ramp": "l/h2_car_ramp", "L-Car-Right-Easy": "l/h3_car_right", "L-Car-Swing-Around": "l/car_swing_around", "L-Cartpole-Target":
    "l/h4_cartpole", "L-Cartpole-Thrust-Hard": "l/hard_cartpole_thrust", "L-Cartpole-Wheels-Hard": "l/hard_cartpole_wheels", "L-Catapult": "l/h0_angrybirds",
    "L-Chain-Lander": "l/chain_lander", "L-Chain-Thrust": "l/chain_thrust", "L-Gears": "l/gears", "L-Grasper": "l/grasp_easy", "L-Grasper-Hard": "l/grasp_hard",
    "L-Level-Puzzle": "l/lever_puzzle", "L-Lorry": "l/h6_lorry", "L-Lunar-Lander": "l/hard_lunar_lander", "L-MuJoCo-Half-Cheetah": "l/mjc_half_cheetah_easy",
    "L-MuJoCo-Half-Cheetah-Hard": "l/mjc_half_cheetah", "L-MuJoCo-Hopper": "l/mjc_hopper_easy", "L-MuJoCo-Hopper-Hard": "l/mjc_hopper", "L-MuJoCo-Swimmer":
    "l/mjc_swimmer", "L-MuJoCo-Walker": "l/mjc_walker_easy", "L-MuJoCo-Walker-Hard": "l/mjc_walker", "L-PR": "l/pr", "L-Pedestal-Fall-Left": "l/h9_morph_direction",
    "L-Pinball": "l/hard_pinball", "L-Platformer-1": "l/h12_platformer_1", "L-Platformer-2": "l/h13_platformer_2", "L-Rail": "l/rail", "L-Simple-Path":
    "l/h5_flappy_bird", "L-Swing-Up": "l/h15_swing_up", "L-Thruster-Goal": "l/h16_thruster_goal", "L-Thruster-Large-Obstacles": "l/h8_maze_2", "L-Thruster-Simple":
    "l/h14_simple_thruster", "L-Thruster-Small-Obstacles-Left": "l/h11_obstacle_avoidance", "L-Thruster-Small-Obstacles-Right": "l/h7_maze_1", "L-Unicycle-Goal":
    "l/h17_unicycle",
}


def read(path):
    page = PdfReader(path).pages[0]
    text = page.get_contents().get_data().decode("latin1")
    height = float(page.mediabox.height)
    with pdfplumber.open(path) as pdf:
        words = [w for w in pdf.pages[0].extract_words() if re.match(r"[SML]-", w["text"])]
    out = {}
    # every drawing is "q X Y W H re W n ... Q": clipped to its panel
    for x, y, w, h, body in re.findall(r"\bq ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re W n(.*?)\bQ\b", text, re.S):
        x, y, w, h = map(float, (x, y, w, h))
        points = [tuple(map(float, p)) for p in re.findall(r"^([\d.-]+) ([\d.-]+) [ml]$", body, re.M)]
        color = re.search(r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(RG|rg)", body)
        if len(points) < 10 or not color or f"{float(color[1]):.2f}" not in COLORS:
            continue
        title = [t["text"] for t in words if x < (t["x0"] + t["x1"]) / 2 < x + w and 0 < height - (y + h) - t["top"] < 25]
        assert len(title) == 1, (title, x, y)
        kind = "band" if body.rstrip().endswith("f") or re.search(r"^f$", body, re.M) else "mean"
        # the panel shows 0 to 1. Left margin w/22, then 100M interactions to the tick of that name (checked on overfit_S.pdf)
        curve = [((px - x - w / 22) / (w * 224.6986 / 246.2161) * 1e8, (py - y) / h) for px, py in points]
        out.setdefault(title[0], {}).setdefault(COLORS[f"{float(color[1]):.2f}"], {})[kind] = curve
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    found, out = {}, {}
    for size in "SML":
        found |= read(a.folder / f"overfit_{size}.pdf")
    assert set(found) == set(NAMES) and len(set(NAMES.values())) == 74
    for title, name in sorted(NAMES.items(), key=lambda x: x[1]):
        at = {}
        for x, y in found[title]["scratch"]["mean"]:
            assert abs(x / EVERY - round(x / EVERY)) < .01 and -.001 < y < 1.001
            at[round(x / EVERY)] = min(1., max(0., round(y, 3)))
        assert sorted(at) in (list(range(20)), list(range(1, 20))), title  # a few plots start at the second evaluation
        out[name] = dict(paper_name=title, solve_rate=[at.get(i) for i in range(20)])
    ends = [r["solve_rate"][-1] for r in out.values()]
    print(len(out), "levels, last evaluation above 0:", sum(e > 0 for e in ends), "at least 0.9:", sum(e >= .9 for e in ends))
    if a.out:
        a.out.write_text(json.dumps(dict(source="arXiv 2410.23208v2, Figures 16 to 18, tabula rasa PPO, mean of five seeds", interactions_per_point=EVERY,
                                         levels=out), separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
