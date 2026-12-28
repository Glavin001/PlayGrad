"""Replay pinned Chromium domain probes with requested gameplay options enabled."""

import gzip
import json

from playgrad.files import sha, write
from reference.player_domains import COUNT
from reference.player_domains import OUT as FRESH
from reference.player_long import GAMES, OUT
from scripts.player_long import replay


def evaluate(fresh=False):
    games = {}
    rows = []
    for game in sorted(GAMES):
        path = (FRESH if fresh else OUT) / (game + ".json.gz")
        source = json.loads(gzip.decompress(path.read_bytes()))
        cases = {}
        for ep in source["episodes"]:
            if not fresh and not ep["kind"].startswith("domain_"):
                continue
            row = replay(game, ep, enable_domains=True)
            cases[str(ep["seed"]) if fresh else ep["kind"]] = row
            rows.append(row)
            if any(k in row for k in ("error", "first", "final_difference")):
                print(
                    game,
                    ep["kind"],
                    ep["seed"],
                    row.get("error"),
                    row.get("first"),
                    row.get("final_difference"),
                )
        if len(cases) != (COUNT if fresh else 3):
            raise ValueError("missing domain probes")
        games[game] = {"source": sha(path), "cases": cases}
    successful = [r for r in rows if "error" not in r]
    return {
        "scope": "Gameplay only. No validation of RGB rendering or visual styling.",
        "count": len(rows),
        "replayed": len(successful),
        "steps": sum(r["steps"] for r in successful),
        "matched_steps_and_rewards": sum("first" not in r for r in successful),
        "matched_final_projection": sum(
            "final_difference" not in r for r in successful
        ),
        "games": games,
    }


if __name__ == "__main__":
    for fresh, name in [(False, "player-domains"), (True, "player-combined")]:
        report = evaluate(fresh)
        write("reports/" + name + ".json", report)
        print({k: v for k, v in report.items() if k != "games"})
