"""Paused Player-1 input translation, based on the pinned browser executor.

The native pointer is persistent. Keyboard controls and virtual relative mouse
events are decoded independently on each decision. See notices/Player-1.txt.
"""

import math

from . import runtime
from .player_clock import DEFAULT_MS, command_ticks
from .player_errors import command_error, relative_range_error

# Requested Chromium viewport -> visible CSS dimensions. Both pages have the
# pinned 16:9 stage. Its padding changes from 16px to 10px at the CSS breakpoint.
STAGES = {(854, 480): (822, 462.375), (640, 360): (620, 348.75)}
ARENA = "player1/base_2d_aim_arena"
CANVAS = {runtime.CRAFT: (1280, 720), runtime.AIM2D: (1138, 640), ARENA: (1138, 640)}


def keys(action):
    for field in ("keys", "key_hold", "key_tap", "key", "code"):
        value = action.get(field)
        if isinstance(value, str):
            value = value.replace("+", ",").split(",")
        if isinstance(value, dict):
            value = [key for key, enabled in value.items() if enabled]
        if isinstance(value, (list, tuple)):
            for key in value:
                key = str(key).lower()
                if key in (" ", "spacebar"):
                    yield "space"
                elif key.strip():
                    yield key.strip()


def button(value, *, native=False):
    if isinstance(value, dict):
        value = value.get("button")
    elif native:
        return None
    name = str(value).strip().lower()
    return name if name in ("left", "right") else None


def click(action, name, native, crafting):
    direct = button(action.get("button"))
    if native or name == "control":
        supplied = button(action.get("mouse_click"), native=native)
        if supplied:
            return supplied
    if name.startswith("mouse_") and (native or crafting):
        if direct and (name == "mouse_click" or native or name == "mouse_" + direct):
            return direct
        if crafting and not native:
            return None
    for side in ("left", "right"):
        if name == "mouse_" + side and (not direct or direct == side):
            return side
        if native and action.get("mouse_" + side) is True:
            return side
    return None


def relative(task, source, stage):
    def delta(key):
        try:
            value = float(source.get(key, 0))
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(value):
            return 0.0
        if abs(value) > 1000:
            raise relative_range_error()
        return value

    dx, dy = delta("dx"), delta("dy")
    if "/base_3d_" in task:
        # The port's camera scales are calibrated to the default screenshot.
        dx *= math.ceil(stage[0]) / 822
        dy *= math.ceil(stage[1]) / 463
    return dx, dy


def pixels(coords, stage):
    if not all(0 <= x <= 1000 for x in coords):
        raise command_error("absolute_pointer_range")
    return [math.floor(min(n - 1, x / 1000 * n)) for x, n in zip(coords, stage, strict=True)]


def logic(point, canvas, stage, zoom):
    scale = min(stage[0] / canvas[0], stage[1] / canvas[1])
    return [
        min(n, max(0, n / 2 + (p - width / 2) / scale / zoom))
        for n, p, width in zip(canvas, point, stage, strict=True)
    ]


def prepare(task, state, action, viewport, *, typed_only=False):
    """Decode a single GymEnv action without mutating the prior snapshot."""
    # Keep the compact controls in Episode. GymEpisode always requires the
    # complete envelope, even when the type field is absent.
    if typed_only and isinstance(action, dict) and "type" not in action:
        raise command_error("action_type")
    try:
        command_ticks(action)
    except ValueError:
        # The same order as InputActionExecutor._validate_action. Classify by
        # the offending field rather than parsing the clock helper's messages.
        if not isinstance(action, dict) or ("type" in action and action["type"] != "game_step_action"):
            raise command_error("action_type") from None
        if "type" in action and (not isinstance(action.get("id"), str) or not action["id"].strip()):
            raise command_error("action_id") from None
        raise command_error("duration_ms") from None
    prior = dict(state)
    device = dict(prior.pop("_input", {}))
    if task == runtime.CRAFT and "kind" in action and "type" not in action:
        return prior, action, device
    stage = STAGES[viewport]
    name = action.get("id", "control").strip().lower()
    mouse = action.get("mouse")
    if not isinstance(mouse, dict):
        mouse = {}
    mode = (
        str(mouse.get("mode", "" if "type" in action or not mouse else "relative")).strip().lower()
    )
    source = action if name == "move_pointer_absolute" else mouse if mode == "absolute" else {}
    coords = (source.get("x"), source.get("y"))
    moved = all(type(n) in (float, int) for n in coords)
    native = moved or (
        device.get("absolute", False) and mode != "relative" and name != "move_pointer"
    )
    old = device.get("hold")
    held = button(action.get("mouse_hold"), native=native or bool(old))
    if not native and name != "control" and held != old:
        held = None
    pressed = click(action, name, native, task == runtime.CRAFT)
    dx = dy = 0
    if not native and (name == "move_pointer" or name == "control" and mode == "relative"):
        dx, dy = relative(task, action if name == "move_pointer" else mouse, stage)

    if native or device:
        # Chromium sends mouseup at the *previous* point, then mousemove,
        # then any new mousedown and optional click. Keep this order on drag.
        if old and old != held and task == runtime.CRAFT:
            from . import craft

            start = device.pop("start")
            if not device.pop("drag", False):
                start = None
            prior = craft.gesture(prior, device["point"], old, start)
        if moved:
            point = pixels(coords, stage)
            if task in CANVAS:
                logical = logic(point, CANVAS[task], stage, prior.get("zoom", 1.0))
                device["point"] = logical
                prior["pointer" if task == runtime.CRAFT else "cursor"] = logical
                if (
                    old == held
                    and old
                    and task == runtime.CRAFT
                    and math.dist(device["start"], logical) >= 7
                ):
                    device["drag"] = True
            elif "pixel" in device:
                dx = (point[0] - device["pixel"][0]) / 0.822
                dy = (point[1] - device["pixel"][1]) / 0.463
            device["pixel"] = point
        if native and held and old != held:
            if task == runtime.CRAFT:
                device["start"] = device["point"]
            else:
                pressed = pressed or held
        device.update(absolute=native, hold=held if native or held == old else None)
        # A native hold emits one mousedown. Only these games also poll the
        # persistent button in their update loop.
        if device["hold"] and task not in (runtime.AIM2D, ARENA, "player1/base_3d_duel"):
            held = None

    if task == runtime.AIM2D and pressed == held == "left":
        # A click bypasses the hold cooldown, then the hold continues firing.
        # Let the existing transition deliver that first shot at the current tick.
        prior["next_fire"] = prior["ticks"]
    if task == runtime.CRAFT and not native:
        pressed = "right" if "right" in (pressed, held) else pressed or held
        held = None
    cmd = {
        "type": "game_step_action",
        "id": "control",
        "duration_ms": action.get("duration_ms", DEFAULT_MS),
        "key_hold": list(keys(action)),
        "mouse": {"mode": "relative", "dx": dx, "dy": dy},
    }
    if pressed:
        cmd["mouse_click"] = {"button": pressed}
    if held:
        cmd["mouse_hold"] = {"button": held}
    return prior, cmd, device
