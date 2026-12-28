"""Player-1 rejection reasons independent of the optional Python browser client.

Messages follow the pinned GymEnv.step, InputActionExecutor and GameEngineCore.
See notices/Player-1.txt. The code identifies the failure independently of text.
"""

_RELATIVE = "relative_pointer_range"
_ERRORS = {"RuntimeError": RuntimeError, "ValueError": ValueError}
_REASONS = {
    "reset_required": (RuntimeError, "Reset the environment before stepping"),
    "action_type": (ValueError, "Expected a validated Player-1 game_step_action"),
    "action_id": (ValueError, "Action id must be a non-empty string"),
    "duration_ms": (
        ValueError,
        "Action duration_ms must be finite and between 1 and 10000",
    ),
    "absolute_pointer_range": (
        RuntimeError,
        "absolute mouse action requires finite x/y in [0, 1000]",
    ),
    _RELATIVE: (RuntimeError, "relative pointer delta must be in [-1000, 1000]"),
}


def command_error(code):
    """Return a built-in exception with a stable, serializable rejection code."""
    kind, message = _REASONS[code]
    exc = kind(message)
    exc.player1_code = code
    return exc


def relative_range_error():
    """Backwards-compatible helper for the relative pointer failure."""
    return command_error(_RELATIVE)


def encode_error(exc):
    """Serialize one rejected Episode.step call for a Player-1 client."""
    # Keep the existing wire format usable by clients with no SDK.
    if getattr(exc, "player1_code", None) == _RELATIVE and type(exc) is not RuntimeError:
        from playwright.async_api import Error

        raw = command_error(_RELATIVE)
        if type(exc) is not Error or str(exc) != "Page.evaluate: Error: " + str(raw):
            raise TypeError("Unexpected Player-1 relative movement error")
        exc = raw
    if type(exc) not in _ERRORS.values():
        raise TypeError("Expected a Player-1 RuntimeError or ValueError")
    return {
        "kind": type(exc).__name__,
        "message": str(exc),
        "code": getattr(exc, "player1_code", None),
    }


def gym_error(record):
    """Reconstruct a GymEnv exception. A local failure has no Chromium stack."""
    kind, message, code = record["kind"], record["message"], record["code"]
    if code is None and kind in _ERRORS:
        return _ERRORS[kind](message)
    if code not in _REASONS:
        raise ValueError("Unknown Player-1 error")
    expected = command_error(code)
    # Older serialized failures omitted the space between the two bounds.
    if (
        code == _RELATIVE
        and message == "relative pointer delta must be in [-1000,1000]"
    ):
        message = str(expected)
    if _ERRORS.get(kind) is not type(expected) or message != str(expected):
        raise ValueError("Inconsistent Player-1 error")
    if code == _RELATIVE:
        from playwright.async_api import Error

        exc = Error("Page.evaluate: Error: " + message)
        exc.player1_code = code
        return exc
    return expected
