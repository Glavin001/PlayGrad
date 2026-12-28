"""Replay standalone Episode against recorded GymEnv commands and rejection headlines."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path

from playgrad.files import read, sha, write
from playgrad.player_episode import Episode
from playgrad.player_errors import encode_error
from reference.player_inputs import INVALID
from scripts.player_inputs import ROOT, check_all, load

# Independent classification of the observed upstream errors. Unknown bindings,
# classes and headlines are intentionally not categorized as a near match.
_VALIDATION = {
    (
        "builtins",
        "ValueError",
        "Expected a validated Player-1 game_step_action",
    ): "action_type",
    ("builtins", "ValueError", "Action id must be a non-empty string"): "action_id",
    (
        "builtins",
        "ValueError",
        "Action duration_ms must be finite and between 1 and 10000",
    ): "duration_ms",
    (
        "builtins",
        "RuntimeError",
        "absolute mouse action requires finite x/y in [0, 1000]",
    ): "absolute_pointer_range",
    (
        "playwright._impl._errors",
        "Error",
        "Page.evaluate: Error: relative pointer delta must be in [-1000, 1000]",
    ): "relative_pointer_range",
}


def compare_rejection(env, command, browser):
    before = deepcopy((env.state, env.count))
    event = None
    try:
        env.step(deepcopy(command))
    except (RuntimeError, ValueError) as exc:
        event = encode_error(exc)

    kind, headline = browser["original_class"], browser["headline"]
    category = _VALIDATION[(browser["binding"], kind, headline)]
    # Retain the engine's entire message. Only the browser binding adds this prefix.
    js = category == "relative_pointer_range"
    reason = headline.removeprefix("Page.evaluate: Error: ") if js else headline
    return {
        "trace": browser["trace"],
        "index": browser["index"],
        "original_class": kind,
        "original_category": category,
        "original_reason": reason,
        "local": event,
        "unchanged": before == (env.state, env.count) and browser["game_unchanged"],
        "same_class": event is not None and kind == event["kind"],
        "same_category": event is not None
        and event["code"] == category
        and event["kind"] == ("RuntimeError" if js else kind),
        "same_reason": event is not None and event["message"] == reason,
    }


def compare(reference=ROOT / "compatibility.json"):
    browser = read(reference)
    originals = {(r["trace"], r["index"]): r for r in browser["comparisons"]}
    if len(originals) != len(browser["comparisons"]):
        raise ValueError("Duplicate browser observation")
    rows, panels = [], {}
    for group, root in (("main", ROOT), ("boundaries", ROOT / "boundaries")):
        panel = check_all(root)
        if (
            browser["trace_sha256"][group] != panel["trace_sha256"]
            or browser["browser"] != panel["browser"]
            or browser["commit"] != panel["commit"]
        ):
            raise ValueError("Browser or trace changed")
        panels[group] = panel
        trace = load(root)
        for key, game in trace["traces"].items():
            if "invalid" not in game:
                continue
            env = Episode(
                "player1/" + game["game"],
                viewport=tuple(game["requested"]),
                errors="standalone",
            )
            env.reset(trace["seed"])
            actions = game.get("invalid_actions", INVALID)
            for i, (command, kind) in enumerate(
                zip(actions, game["invalid"], strict=True)
            ):
                observed = originals.pop((group + "/" + key, i))
                if observed["original_class"] != kind:
                    raise ValueError("Browser binding drift")
                rows.append(compare_rejection(env, command, observed))
    if originals:
        raise ValueError("Missing commands")
    totals = {
        k: sum(p[k] for p in panels.values())
        for k in (
            "commands",
            "accepted",
            "failed_rows",
            "validation_differences",
            "invalid_commands",
            "exception_type_differences",
        )
    }
    if totals["invalid_commands"] != len(rows) or totals[
        "exception_type_differences"
    ] != sum(not r["same_class"] for r in rows):
        raise ValueError("Inconsistent command replay")
    return {
        "mode": "playgrad.player_episode.Episode",
        "browser": browser["browser"],
        "commit": browser["commit"],
        "original_observations_sha256": sha(reference),
        "trace_sha256": browser["trace_sha256"],
        **totals,
        "category_differences": sum(not r["same_category"] for r in rows),
        "reason_differences": sum(not r["same_reason"] for r in rows),
        "state_differences": sum(not r["unchanged"] for r in rows),
        "categories": dict(Counter(r["original_category"] for r in rows)),
        "comparisons": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=ROOT / "compatibility.json")
    args = parser.parse_args()
    result = compare(args.reference)
    write(args.out, result)
    print({k: v for k, v in result.items() if k != "comparisons"})
    if result["commands"] != result["accepted"] or any(
        result[k]
        for k in (
            "failed_rows",
            "validation_differences",
            "category_differences",
            "reason_differences",
            "state_differences",
        )
    ):
        raise SystemExit(1)
