"""Timing of paused GameEngineCore.advance in Player-1 (notices/Player-1.txt)."""

DEFAULT_MS = 200
STEP_MS = 1000 / 60


def command_ticks(command):
    """Validate a duration and round this decision independently, as in GymEnv.

    Only real-time frame callbacks carry elapsed time across calls. Paused
    advance() performs Math.max(1, Math.round(duration / stepMs)). Preserve
    the division order for IEEE-754 half-ticks, including 125 ms -> 7 ticks.
    """
    if not isinstance(command, dict):
        raise ValueError("expected a Player-1 command")  # noqa: TRY004 - upstream error type
    if "type" in command:
        if command["type"] != "game_step_action":
            raise ValueError("expected a game_step_action")
        if not isinstance(command.get("id"), str) or not command["id"].strip():
            raise ValueError("action id must be a nonempty string")
        if "duration_ms" not in command:
            raise ValueError("game_step_action requires duration_ms")
    value = command.get("duration_ms", DEFAULT_MS)
    if type(value) not in (int, float) or not 1 <= value <= 10000:
        raise ValueError("duration_ms must be a finite number from 1 to 10000")
    steps = value / STEP_MS
    whole = int(steps)
    return max(1, whole + (steps - whole >= 0.5))
