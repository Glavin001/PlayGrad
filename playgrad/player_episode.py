"""Player-1 paused Gym commands with optional decision-count truncation."""

from playgrad import runtime
from playgrad.player_clock import DEFAULT_MS, command_ticks
from playgrad.player_controls import response
from playgrad.player_errors import command_error, encode_error, gym_error
from playgrad.player_inputs import STAGES, button, prepare


def native_action(task, command):
    command_ticks(command)
    if not command or command.keys() == {"duration_ms"}:
        command = {
            "type": "game_step_action",
            "id": "wait",
            "duration_ms": command.get("duration_ms", DEFAULT_MS),
        }
    # Keep the historical compact triples for the viewer and archived policies.
    # Other durations must travel with the command through runtime.replay().
    if (
        task not in (runtime.AIM, runtime.AIM2D)
        or command.get("duration_ms", DEFAULT_MS) != DEFAULT_MS
    ):
        return command
    return aim_control(task, command)


def aim_control(task, command):
    mouse = command.get("mouse", {})
    if mouse.get("mode", "relative") != "relative":
        raise ValueError("expected a relative pointer")
    held = button(command.get("mouse_hold")) == "left"
    pressed = button(command.get("mouse_click")) == "left"
    fire = 2 if task == runtime.AIM2D and held else int(pressed or held)
    return [mouse.get("dx", 0), mouse.get("dy", 0), fire]


class Episode:
    """Paused Player-1 commands with optional decision-count truncation.

    Typed commands use GymEnv's Playwright Error for engine rejections when
    the SDK is installed (the Docker default). Set errors="standalone" to
    keep built-in exceptions regardless of installed packages, or "playwright"
    to require the SDK at construction. Compact commands always use built-ins.
    No option starts a browser.
    """

    _typed_only = False

    def __init__(self, task, max_decisions=None, *, viewport=(854, 480), errors="auto"):
        if task not in runtime.TASKS or not task.startswith("player1/"):
            raise ValueError(task)
        if max_decisions is not None and (
            type(max_decisions) is not int or max_decisions < 1
        ):
            raise ValueError("max_decisions must be a positive integer or None")
        if viewport not in STAGES:
            raise ValueError(f"Supported Chromium viewport sizes are {tuple(STAGES)}")
        if errors not in ("auto", "standalone", "playwright"):
            raise ValueError("errors must be auto, standalone or playwright")
        if errors == "playwright":
            from playwright.async_api import Error  # noqa: F401

        self.errors = errors
        self.viewport = viewport
        self.task = task
        self.limit = max_decisions
        self.state = None
        self.count = 0

    def reset(self, seed=42, options=None):
        opts = dict(options or {})
        difficulty = opts.pop("difficulty", 1)
        from . import player_domains

        self.domains = player_domains.parse(seed, opts)
        scales = response(self.task.split("/")[1], seed, opts)
        previous = self.state
        self.state = runtime.reset(self.task, seed, difficulty=difficulty)
        if self.domains:
            self.state = player_domains.apply(
                self.task, seed, difficulty, self.state, self.domains
            )
        if scales:
            self.state["control_response"] = scales
        # In-place Gym resets clear button lifecycles. These two games keep
        # the current cursor coordinates across resets on the same page.
        if previous and self.task in (runtime.AIM2D, runtime.CRAFT):
            field = "cursor" if self.task == runtime.AIM2D else "pointer"
            self.state[field] = list(previous[field])
        self.count = 0
        return self.state

    def step(self, command):
        if self.state is None or self.state["terminated"] or self.state["truncated"]:
            raise command_error("reset_required")
        try:
            prior, action, device = prepare(
                self.task, self.state, command, self.viewport, typed_only=self._typed_only
            )
        except RuntimeError as exc:
            # Only the typed relative-range rejection originates in JS via
            # page.evaluate. Absolute range and lifecycle errors are Python.
            if (
                self.errors == "standalone"
                or getattr(exc, "player1_code", None) != "relative_pointer_range"
                or command.get("type") != "game_step_action"
            ):
                raise
            try:
                mapped = gym_error(encode_error(exc))
            except ModuleNotFoundError as missing:
                # Allow lightweight installs without masking a broken SDK.
                if self.errors != "auto" or missing.name != "playwright":
                    raise
            else:
                raise mapped from None
            raise
        nxt = runtime.step(self.task, prior, native_action(self.task, action))
        if device:
            nxt["_input"] = device
        if self.task == runtime.CRAFT:
            nxt["reward"] = nxt["score"] - self.state["score"]
        self.count += 1
        if self.count == self.limit and not nxt["terminated"]:
            nxt = dict(nxt, truncated=True, reason="time_limit")
        self.state = nxt
        return nxt
