"""Write docs/level-status.md: for each level, whether it was won, and which training results exist.

python scripts/level_status.py   (reads docs/level-check.json and docs/paper-ppo.json, see scripts/paper_curves.py)
"""
import json
from pathlib import Path

DOCS = Path(__file__).parents[1] / "docs"
# Medians over three seeds, from "PPO comparison" in stability-journal.md: training decisions until reliable wins in original Kinetix
BOTH = {"l/h4_cartpole": ("won, 6.3M", "won, 2.6M"), "l/mjc_half_cheetah": ("won, 5.2M", "won, 0.6M"),
        "l/mjc_walker": ("won, 11.5M", "won, 3.0M"), "l/mjc_hopper": ("not won in 20M", "won, 3.0M")}
EARLIER = "s/h4_thrust_aim", "s/h2_one_wheel_car", "m/arm_left"


# Saved in Kinetix's files up to v0.1.0. Its loader never read them, and "Kinetix v1.0.0" (2025-03-22) overwrote them with 9.81. See stability-journal.md
PAPER_GRAVITY = {"l/h4_cartpole": 2.2, "l/h5_flappy_bird": 4.4, "l/h7_maze_1": 0, "l/h8_maze_2": 0, "l/h11_obstacle_avoidance": 1.6, "l/h12_platformer_1": 1.8,
                 "l/h13_platformer_2": 1.8, "l/h14_simple_thruster": 0, "l/h16_thruster_goal": 4.4, "l/h17_unicycle": 1.2}


def main():
    levels = json.loads((DOCS / "level-check.json").read_text())
    paper = json.loads((DOCS / "paper-ppo.json").read_text())
    step, paper = paper["interactions_per_point"] / 1e6, paper["levels"]
    names = sorted(levels, key=lambda n: ("sml".index(n[0]), n))
    can = [n for n in names if levels[n]["original"]]
    assert set(BOTH) | set(EARLIER) <= set(can) and set(paper) == set(levels)
    rows = ["| Level | Name in the paper | Paper's PPO: best solve rate, first at 90% or more | Won here in original Kinetix | Our PPO in original Kinetix | NablaEngine + NablaPO |",
            "|---|---|---|---|---|---|"]
    for n in names:
        rate = [x or 0 for x in paper[n]["solve_rate"]]
        first = next((f", {i * step:.0f}M" for i, x in enumerate(rate) if x >= .9), "")
        a, b = BOTH.get(n, ("not run", "only small tests before the fix" if n in EARLIER else "not run"))
        rows.append(f"| `{n}`{' (g)' if n in PAPER_GRAVITY else ''} | {paper[n]['paper_name']} | {max(rate):.0%}{first} | {'yes' if n in can else 'not found'} | {a} | {b} |")
    never = [n for n in names if not any(paper[n]["solve_rate"][1:])]
    (DOCS / "level-status.md").write_text(f"""# Every level: can it be won, and which results exist

Made by `scripts/level_status.py`.

- **Paper's PPO:** the Kinetix authors trained PPO from scratch on each level: 100M decisions, five seeds. The numbers come from the vector plots in the paper's source
  (`scripts/paper_curves.py`, `docs/paper-ppo.json`) and are means over the seeds, every {step:.1f}M decisions. Their set-up differs from ours: transformer network,
  a list of objects as observation, discrete buttons. It is a published reference, not a matched comparison.
- **Won here:** a stored list of commands reaches the goal in original Kinetix at the version this study uses. "Not found" means that a search did not find one. It does not mean impossible.
- **Ours:** decisions until the policy wins reliably in original Kinetix, median of three seeds.
- **(g):** this level was designed with weaker gravity: {', '.join(f'`{n}` {g}' for n, g in PAPER_GRAVITY.items())}. A bug in Kinetix's loader makes every
  level run at 9.81. The paper's result almost certainly belongs to the designed gravity, so it cannot be compared with ours.

{len(can)} of {len(levels)} levels were won here. {len(BOTH)} have both of our training results. The paper's PPO never won {len(never)}: {', '.join(f'`{n}`' for n in never)}.

{chr(10).join(rows)}

Not found here: {', '.join(f'`{n}`' for n in names if n not in can)}. See `stability-journal.md`.
""")
    print(len(can), [sum(n[0] == s for n in can) for s in "sml"], [n for n in names if n not in can], "paper never:", never)


if __name__ == "__main__":
    main()
