"""Write docs/level-status.md: for each level, whether it was won, and which training results exist.

PYTHONPATH=. python scripts/level_status.py   (reads docs/level-check.json and docs/paper-ppo.json, see scripts/paper_curves.py)
"""
import json
from pathlib import Path

from playgrad.gravity import SAVED

DOCS = Path(__file__).parents[1] / "docs"
# Medians over three seeds, from "PPO comparison" in stability-journal.md: training decisions until reliable wins in original Kinetix
BOTH = {"l/h4_cartpole": ("won, 6.3M, at gravity 9.81", "won, 2.6M, at gravity 9.81"), "l/mjc_half_cheetah": ("won, 5.2M", "won, 0.6M"),
        "l/mjc_walker": ("won, 11.5M", "won, 3.0M. With the Swing-Up recipe three of three, .49M"), "l/mjc_hopper": ("not won in 20M", "won, 3.0M. With the Swing-Up recipe three of three, 3.5M")}
# From "NablaEngine + NablaPO on the levels where PPO does worst" in stability-journal.md
WORST = {"l/mjc_walker_easy": "won, 1.3M", **{n: "never won in 20M (one seed)" for n in ("l/car_swing_around", "l/h2_car_ramp", "l/h6_lorry")},
         "l/car_swing_around": "not a fair test: its goal ball rolls away in our physics and not in the original. Never won in the original. In our physics, random pushes that last win it on three of three",
         **{n: "with the Swing-Up recipe none of three in 6M" for n in ("l/car_launch", "l/rail", "l/lever_puzzle", "l/grasp_hard", "s/h9_explode_then_thrust_over")},
         "l/h2_car_ramp": "never won in 20M (one seed). With the Swing-Up recipe none of three in 6M. With random pushes that last three of seven in 6M. Two of the failed seeds trained on to 16M: one wins and keeps it, the other wins nine of the last ten. **Four new seeds at 16M: three win and keep it, from 4.0M, 4.8M and 11.5M. PPO on the same physics, with and without the pushes: none of six in 39M.** Won with practice starts",
         "l/h15_swing_up": "one of three seeds with the cap at 3 (won from 3.1M to 5.4M), none of three at 1.4, none of one at 1. With practice starts along the scripted win: one of three, later lost. At noise .8 three of three, kept, as PPO with the same starts. Without help at noise .8: one of three, lost in the original at the end. With the games spread over time as well: two of three without help, kept in the original. On four new seeds two of four, kept in the original. Cap 2 does not help (three of seven, against four of seven at 3). PPO without help on our physics: two of three in 39M decisions, from 11M and 14M. With random pushes that last three of three, kept",
         "m/h16_thrustcontrol_right": "won and kept within 5M by one of three seeds with the thruster slope, by none without"}
EARLIER = "s/h4_thrust_aim", "s/h2_one_wheel_car", "m/arm_left"

# Levels whose gravity we restored (playgrad/gravity.py). Won there by search, "Search with the saved gravity applied" in stability-journal.md. The other searches were at 9.81
RESTORED_WON = {f"l/{n}" for n in ("h8_maze_2", "h11_obstacle_avoidance", "h12_platformer_1", "h13_platformer_2", "h16_thruster_goal")}


def main():
    levels = json.loads((DOCS / "level-check.json").read_text())
    paper = json.loads((DOCS / "paper-ppo.json").read_text())
    step, paper = paper["interactions_per_point"] / 1e6, paper["levels"]
    names = sorted(levels, key=lambda n: ("sml".index(n[0]), n))
    solved = {f"{p.stem[0]}/{p.stem[2:]}": "BALANCE = True" in p.read_text() for p in (DOCS.parent / "solutions").glob("[sml]_*.py")}
    hand = [n for n in names if solved.get(n) is False]
    can = [n for n in names if (n in RESTORED_WON or n in hand if n in SAVED else levels[n]["original"])]
    assert set(BOTH) - set(SAVED) | set(EARLIER) | set(WORST) <= set(can) and set(paper) == set(levels)
    rows = ["| Level | Name in the paper | Paper's PPO: best solve rate, first at 90% or more | Won here in original Kinetix | Hand-written controller | Our PPO in original Kinetix | NablaEngine + NablaPO |",
            "|---|---|---|---|---|---|---|"]
    for n in names:
        rate = [x or 0 for x in paper[n]["solve_rate"]]
        first = next((f", {i * step:.0f}M" for i, x in enumerate(rate) if x >= .9), "")
        a, b = BOTH.get(n, ("not run", WORST.get(n, "only small tests before the fix" if n in EARLIER else "not run")))
        c = {None: "not yet", True: "balances only", False: "yes"}[solved.get(n)] if n != "l/h6_lorry" else "none found: a win is about 1.5% luck"
        rows.append(f"| `{n}`{' (g)' if n in SAVED else ''} | {paper[n]['paper_name']} | {max(rate):.0%}{first} | {'yes' if n in can else 'not tested since' if n in SAVED else 'not found'} | {c} | {a} | {b} |")
    never = [n for n in names if not any(paper[n]["solve_rate"][1:])]
    (DOCS / "level-status.md").write_text(f"""# Every level: can it be won, and which results exist

Made by `scripts/level_status.py`.

- **Paper's PPO:** the Kinetix authors trained PPO from scratch on each level: 100M decisions, five seeds. The numbers come from the vector plots in the paper's source
  (`scripts/paper_curves.py`, `docs/paper-ppo.json`) and are means over the seeds, every {step:.1f}M decisions. Their set-up differs from ours: transformer network,
  a list of objects as observation, discrete buttons. It is a published reference, not a matched comparison.
- **Won here:** a stored list of commands reaches the goal in original Kinetix at the version this study uses. "Not found" means that a search did not find one, "not tested since" that we only searched before restoring the gravity. Neither means impossible.
- **Hand-written controller:** `solutions/` has one that reacts to the state and wins the start and most of 16 varied games, in both simulators. "Balances only": the goal is, or may be,
  out of reach, and the controller lasts to the end without losing. "Not yet" says nothing about the level.
- **Ours:** decisions until the policy wins reliably in original Kinetix, median of three seeds unless noted.
- **(g):** the authors designed this level with weaker gravity: {', '.join(f'`{n}` {abs(round(g, 1)):g}' for n, g in SAVED.items())}. A bug in Kinetix lost it and plays every
  level at 9.81. We restored it in both simulators (`playgrad/gravity.py`), so these levels differ from the public Kinetix. The columns "won here" and "controller" are at the restored gravity.

{len(can)} of {len(levels)} levels were won here. {len(hand)} have a hand-written controller that wins. {len(BOTH)} have both of our training results. The paper's PPO never won {len(never)}: {', '.join(f'`{n}`' for n in never)}.

{chr(10).join(rows)}

Not won here: {', '.join(f'`{n}`' for n in names if n not in can)}. See `stability-journal.md`.
""")
    print(len(can), [sum(n[0] == s for n in can) for s in "sml"], [n for n in names if n not in can], "paper never:", never)


if __name__ == "__main__":
    main()
