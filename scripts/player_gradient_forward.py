"""Exact seeded hashes of serialized forward states before/after sharing camera geometry."""

import hashlib
import json

from playgrad import threed


# The two pre-animation archives cover all fields present at capture time.
# Keep those exact hashes and also test the extended state independently.
CHASE_RENDER_FIELDS = (
    "player_moving", "target_moving", "player_heading", "target_visual_heading",
    "player_stride_ms", "target_stride_ms",
)


def forward_signatures(*, legacy_clock=False, include_animation=False):
    """Hash every transition, including the historical camera extraction panel.

    Older probes carried fractional ticks between actions. Only this regression
    fixture reconstructs those exact step counts and serialized remainders.
    Both panels execute the same public simulator and physical transitions.
    """
    result = {}
    for game in threed.IDS:
        hasher = hashlib.sha256()
        for seed in [13, 42, 709, 3201]:
            state = threed.reset(game, seed)
            for t in range(16):
                command = {
                    "mouse": {"dx": 123 - 53 * (t % 6), "dy": 453 - 123 * (t % 7)},
                    "key_hold": [["w"], ["a", "w"], ["d", "s"], [], ["space"]][t % 5],
                    "duration_ms": [75, 125, 200][t % 3],
                }
                if t % 4 == 0:
                    command["mouse_click"] = {"button": "left"}
                if t % 5 == 0:
                    command["mouse_hold"] = {"button": "left"}
                if legacy_clock:
                    ticks, residue = divmod(
                        state["residue"] + command["duration_ms"] * 60, 1000
                    )
                    command["duration_ms"] = ticks * 1000 / 60
                state = threed.step(game, state, command)
                if legacy_clock:
                    state["residue"] = residue
                snapshot = state
                if game == "base_3d_navigate_chase" and not include_animation:
                    snapshot = state.copy()
                    for key in CHASE_RENDER_FIELDS:
                        del snapshot[key]
                hasher.update(json.dumps(snapshot, sort_keys=True, allow_nan=False).encode())
                if state["terminated"] or state["truncated"]:
                    break
        result[game] = hasher.hexdigest()
    return result
