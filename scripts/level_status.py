"""Write docs/level-status.md: for each level that can be won, which training comparisons exist.

python scripts/level_status.py   (reads docs/level-check.json and docs/ppo-comparison.json)
"""
import json
from pathlib import Path

DOCS = Path(__file__).parents[1] / "docs"
# Medians over three seeds, from "PPO comparison" in stability-journal.md: training decisions until reliable wins in original Kinetix
BOTH = {"l/h4_cartpole": ("won, 6.3M", "won, 2.6M"), "l/mjc_half_cheetah": ("won, 5.2M", "won, 0.6M"),
        "l/mjc_walker": ("won, 11.5M", "won, 3.0M"), "l/mjc_hopper": ("not won in 20M", "won, 3.0M")}
EARLIER = "s/h4_thrust_aim", "s/h2_one_wheel_car", "m/arm_left"


def main():
    levels = json.loads((DOCS / "level-check.json").read_text())
    can = [n for n in sorted(levels, key=lambda n: ("sml".index(n[0]), n)) if levels[n]["original"]]
    assert set(BOTH) | set(EARLIER) <= set(can)
    rows = ["| Level | Original Kinetix + PPO | NablaEngine + NablaPO, full precision | Compared |", "|---|---|---|---|"]
    for n in can:
        a, b = BOTH.get(n, ("not run", "not run"))
        rows.append(f"| `{n}` | {a} | {b} | {'**yes**' if n in BOTH else 'no, only small tests before the fix' if n in EARLIER else 'no'} |")
    left = [n for n in levels if n not in can]
    (DOCS / "level-status.md").write_text(f"""# Which levels have a training comparison

Made by `scripts/level_status.py`. {len(can)} of {len(levels)} levels have a verified win in original Kinetix. {len(BOTH)} of those have both training results.
Numbers are training decisions until the policy wins reliably in original Kinetix, median of three seeds.

{chr(10).join(rows)}

No verified win, so not a training target: {', '.join(f'`{n}`' for n in left)}. See `stability-journal.md`.
""")
    print(len(can), [sum(n[0] == s for n in can) for s in "sml"], left)


if __name__ == "__main__":
    main()
