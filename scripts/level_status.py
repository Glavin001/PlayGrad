"""Write docs/level-status.md: for each level, whether it was won, and which training results exist.

PYTHONPATH=. python scripts/level_status.py   (reads docs/level-check.json and docs/paper-ppo.json, see scripts/paper_curves.py)
"""
import json
from pathlib import Path

from playgrad.gravity import SAVED

DOCS = Path(__file__).parents[1] / "docs"
# What our PPO did and what NablaPO did, in original Kinetix. Sources: docs/findings.md, docs/runs.csv and, for the first four, docs/ppo-comparison.json (medians of seeds 1 to 3)
RECIPE = "limit 3, noise .8, spread games, no pushes"
OURS = {
    "l/h4_cartpole": ("Jax2D: won, 6.3M. NablaEngine: won, 9.4M. At gravity 9.81", "won, 2.6M, at gravity 9.81"),
    "l/mjc_half_cheetah": ("Jax2D: won, 5.2M. NablaEngine: won, 5.8M", "won, 0.6M"),
    "l/mjc_walker": ("Jax2D: won, 11.5M. NablaEngine: won, 21.5M", f"won, 3.0M. With {RECIPE}: 3 of 3, 0.5M"),
    "l/mjc_hopper": ("Jax2D: none of 3 in 20M. NablaEngine: none of 3 in 79M", f"won, 3.0M. With {RECIPE}: 3 of 3, 3.5M"),
    "l/mjc_walker_easy": (None, "won, 1.3M"),
    "l/h2_car_ramp": ("NablaEngine: none of 3 in 39M, with pushes none of 3. With practice starts won, 18.4M (one seed)",
                      "**With pushes, new seeds, 16M: 3 of 4**, from 4.0M, 4.8M and 11.5M. The same setup on seeds 1 to 7 at 5M to 6M: 3 of 7. Without pushes: none of 3 in 6M, none of 1 in 20M. With practice starts and limit 3: won, 0.8M (one seed)"),
    "l/h15_swing_up": ("NablaEngine: 1 of 3 in 39M, from 16.8M, a second one only in the training physics. With practice starts 3 of 3 in 79M",
                       f"With {RECIPE}, new seeds, 6M: 2 of 4, from 0.6M and 2.8M. **With pushes, new seeds, 16M: 3 of 3**, from 0.3M, 0.3M and 4.6M. Seeds used before: 3 of 3 in 6M. Limit 3 at noise .2: 1 of 3, lost again. Limit 1: none of 1 in 20M"),
    **{n: (None, f"**none of 3 in 16M with pushes**, none of 3 in 6M with {RECIPE}") for n in ("l/car_launch", "l/rail")},
    "l/car_swing_around": (None, "**leave out:** the goal ball rolls away in our physics and not in the original, so training plays another game. Never won in the original"),
    "l/h6_lorry": (None, "**leave out:** a win is about 1.5% luck as authored. None of 1 in 20M"),
    "m/h16_thrustcontrol_right": (None, "none of 3 in 5M, with a slope for thrusters that are off 1 of 3"),
    **{n: (None, f"none of 3 in 6M with {RECIPE}") for n in ("l/lever_puzzle", "l/grasp_hard", "s/h9_explode_then_thrust_over")}}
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
    assert set(OURS) - set(SAVED) | set(EARLIER) <= set(can) and set(paper) == set(levels)
    rows = ["| Level | Name in the paper | Paper's PPO: best solve rate, first at 90% or more | Won here in original Kinetix | Hand-written controller | PPO, our runs | NablaEngine + NablaPO |",
            "|---|---|---|---|---|---|---|"]
    for n in names:
        rate = [x or 0 for x in paper[n]["solve_rate"]]
        first = next((f", {i * step:.0f}M" for i, x in enumerate(rate) if x >= .9), "")
        a, b = OURS.get(n, (None, "only small tests before 2026-12-28" if n in EARLIER else "not run"))
        c = {None: "not yet", True: "balances only", False: "yes"}[solved.get(n)] if n != "l/h6_lorry" else "none found: a win is about 1.5% luck"
        rows.append(f"| `{n}`{' (g)' if n in SAVED else ''} | {paper[n]['paper_name']} | {max(rate):.0%}{first} | {'yes' if n in can else 'not tested since' if n in SAVED else 'not found'} | {c} | {a or 'not run'} | {b} |")
    never = [n for n in names if not any(paper[n]["solve_rate"][1:])]
    (DOCS / "level-status.md").write_text(f"""# Every level: can it be won, and which results exist

Made by `scripts/level_status.py`.

- **Paper's PPO:** the Kinetix authors trained PPO from scratch on each level: 100M decisions, five seeds. The numbers come from the vector plots in the paper's source
  (`scripts/paper_curves.py`, `docs/paper-ppo.json`) and are means over the seeds, every {step:.1f}M decisions. Their set-up differs from ours: transformer network,
  a list of objects as observation, discrete buttons. It is a published reference, not a matched comparison.
- **Won here:** a stored list of commands reaches the goal in original Kinetix at the version this study uses. "Not found" means that a search did not find one, "not tested since" that we only searched before restoring the gravity. Neither means impossible.
- **Hand-written controller:** `solutions/` has one that reacts to the state and wins the start and most of 16 varied games, in both simulators. "Balances only": the goal is, or may be,
  out of reach, and the controller lasts to the end without losing. "Not yet" says nothing about the level.
- **Our runs** (last two columns) are judged in original Kinetix, normal start, no noise. \"M\" is millions of decisions until the policy wins and keeps winning, for \"won\" the median of three seeds by the older measure (90% of the saves of the next 4M win). Every other number is the first of ten winning saves in a row, so do not compare the two closely. \"None of 3 in 6M\" means not within 6M, not that it cannot.
  Terms, evidence and what was help: [findings.md](findings.md).
- **(g):** the authors designed this level with weaker gravity: {', '.join(f'`{n}` {abs(round(g, 1)):g}' for n, g in SAVED.items())}. A bug in Kinetix lost it and plays every
  level at 9.81. We restored it in both simulators (`playgrad/gravity.py`), so these levels differ from the public Kinetix. The columns "won here" and "controller" are at the restored gravity.

{len(can)} of {len(levels)} levels were won here. {len(hand)} have a hand-written controller that wins. {sum(a is not None for a, _ in OURS.values())} have results of both PPO and NablaPO on our physics. The paper's PPO never won {len(never)}: {', '.join(f'`{n}`' for n in never)}.

{chr(10).join(rows)}

Not won here: {', '.join(f'`{n}`' for n in names if n not in can)}. See `stability-journal.md`.
""")
    print(len(can), [sum(n[0] == s for n in can) for s in "sml"], [n for n in names if n not in can], "paper never:", never)


if __name__ == "__main__":
    main()
