"""Shared math and input clock for the pinned Player-1 3D tasks."""

from dataclasses import dataclass
from math import atan2, cos, log, pi, sin, sqrt

from playgrad.craft import Stream
from playgrad.player_gradients import camera_delta, movement_delta


class RNG(Stream):
    def uniform(self, a, b):
        return a + (b - a) * self.random()

    def choice(self, items):
        return items[int(self.random() * len(items))]

    def normal(self, sigma):
        while True:
            z = sqrt(-2 * log(1 - self.random())) * cos(2 * pi * self.random())
            if abs(z) <= 3:
                return z * sigma


def domain(seed, name, mask):
    salt = 2166136261
    for char in ("game_gym__" + name).encode():
        salt = ((salt ^ char) * 16777619) & 0xFFFFFFFF
    v = seed ^ salt
    v = ((v ^ v >> 16) * 0x21F0AAAD) & 0xFFFFFFFF
    v = ((v ^ v >> 15) * 0x735A2D97) & 0xFFFFFFFF
    return RNG(v ^ v >> 15 ^ mask)


def recovery(seed):
    return domain(seed, "scene", 0x7265636F)


def camera(seed, master=None):
    if master is not None:
        return RNG(master ^ 0x63616D32)
    return domain(seed, "camera", 0x63616D32)


def behavior_rng(e, default):
    return RNG(e["behavior_rng"]) if "behavior_rng" in e else default


def wrap(angle):
    return atan2(sin(angle), cos(angle))


def clip(value, lo, hi):
    return min(hi, max(lo, value))


def nearest(p, a, b):
    dx, dz = b[0] - a[0], b[1] - a[1]
    t = clip(((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / (dx * dx + dz * dz or 1), 0, 1)
    return a[0] + dx * t, a[1] + dz * t


@dataclass(frozen=True)
class Controls:
    keys: set
    dx: float
    dy: float
    click: str
    held: str

    @property
    def horizontal(self):
        return int("d" in self.keys) - int("a" in self.keys)

    @property
    def forward(self):
        return int("w" in self.keys) - int("s" in self.keys)

    def move(self, yaw, speed):
        return movement_delta(yaw, speed, self.forward, self.horizontal)

    def look(self, s, limit):
        s["yaw"], s["pitch"] = camera_delta(s["yaw"], s["pitch"], self.dx, self.dy, -limit, limit)


def controls(action, gain=1):
    raw = action.get("key_hold", []) + action.get("key_tap", [])
    aliases = {"arrowup": "w", "arrowdown": "s", "arrowright": "d", "arrowleft": "a"}
    keys = {aliases.get(k.lower(), k.lower().removeprefix("key")) for k in raw}
    mouse = action.get("mouse", {})
    if mouse.get("mode", "relative") != "relative":
        raise ValueError("relative input required")
    dx, dy = mouse.get("dx", 0), mouse.get("dy", 0)
    if not (abs(dx) <= 1000 and abs(dy) <= 1000):
        raise ValueError("relative input outside [-1000,1000]")
    return Controls(
        keys,
        dx * gain,
        dy * gain,
        action.get("mouse_click", {}).get("button"),
        action.get("mouse_hold", {}).get("button"),
    )
