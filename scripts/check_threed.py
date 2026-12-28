"""Compare independent default-scene transitions to recorded Gym traces."""

from playgrad import threed
from playgrad.files import read, write


def compare(game, case=""):
    folder = "reports/threed" + (f"/{case}" if case else "")
    rows = read(f"{folder}/{game}.json")
    state = threed.reset(game, rows[0]["seed"])
    errors = {}

    def check(key, a, b):
        diff = abs(a - b) if isinstance(b, (int, float)) else int(a != b)
        errors[key] = max(errors.get(key, 0), diff)

    for row in rows:
        if row["action"]:
            state = threed.step(game, state, row["action"])
        for key in ("score", "reward"):
            check(key, state[key], row[key])
        check("terminal", state["terminated"], row["terminal"])
        check("time", state["ticks"] * 1000 / 60, row["time"])
        for key in (
            "x",
            "y",
            "z",
            "angle",
            "yaw",
            "pitch",
            "grounded",
            "magazine_ammo",
            "reserve_ammo",
            "attack_state",
        ):
            if key in row["player"] and key in state:
                check(key, state[key], row["player"][key])
        if "camera_pitch" in row["player"]:
            check("camera_pitch", state["pitch"], row["player"]["camera_pitch"])
        if case and "charge_progress_ms" in row["player"]:
            check(
                "charge_progress_ms",
                state["charge"] * 1000,
                row["player"]["charge_progress_ms"],
            )
        if case and "reloading" in row["player"]:
            check("reloading", bool(state["reload"]), row["player"]["reloading"])
        others = {e["id"]: e for e in row["entities"] if e["type"] in ("enemy", "coin")}
        entities = state.get("enemies", state.get("coins", []))
        if entities or others:
            check("entity_count", len(entities), len(others))
        for obj in entities:
            e = others.get(obj["id"])
            check("entity_id", e is not None, True)
            if e is None:
                continue
            for key in (
                "x",
                "y",
                "z",
                "lane",
                "health",
                "heading",
                "combat_state",
                "locomotion_state",
                "archetype",
                "shots_fired",
                "attacks",
                "hits",
                "direction_changes",
            ):
                if key in e and key in obj:
                    check("entity_" + key, obj[key], e[key])
        for key in ("target", "goal"):
            if key in state:
                e = next(e for e in row["entities"] if e["id"] == key)
                for axis, u in zip(("x", "z"), state[key]):
                    check(key + "_" + axis, u, e[axis])
        if "checkpoint" in state:
            e = next(
                e
                for e in row["entities"]
                if e.get("active") and e["type"] == "checkpoint"
            )
            for axis, a, b in zip(("x", "y"), *state["checkpoint"]):
                check("checkpoint_" + axis, (a + b) / 2, e[axis])
    result = {"errors": errors, "steps": len(rows) - 1, "seed": rows[0]["seed"]}
    if case:
        result["final_score"] = state["score"]
    return result


if __name__ == "__main__":
    failed = False
    for case in ("", "scoring", "seed13"):
        result = {game: compare(game, case) for game in threed.IDS}
        suffix = "-" + case if case else ""
        write(f"reports/threed{suffix}.json", result)
        for game, row in result.items():
            error = max(row["errors"].values())
            print(
                case or "baseline",
                game,
                row["steps"],
                row.get("final_score", ""),
                error,
            )
            failed |= error > 1e-5 or case == "scoring" and row["final_score"] < 1
    raise SystemExit(int(failed))
