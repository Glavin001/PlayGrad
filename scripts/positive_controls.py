"""Fixed open-loop examples for the gaps in the 100-script Kinetix panel.

Schedules depend only on static layout, binding and goal geometry. This is an
illustrative positive-control search, never a new estimate of success rates.
"""

import argparse
from pathlib import Path

import numpy as np

from playgrad.files import read, sha, write
from playgrad.physics import load
from scripts.kinetix_matrix_policy import HORIZON, signature

N = 48
BASE = Path("reports/kinetix_matrix_long.json")
CASES = tuple(
    sorted(
        name
        for name, r in read(BASE)["levels"].items()
        if r["status"] == "no_shared_success"
    )
)
FLIGHT = {
    "l/h5_flappy_bird",
    "l/h7_maze_1",
    "m/h16_thrustcontrol_right",
    "m/h17_thrustcontrol_left",
}


def flight(name, scene, actions):
    """Analytic free-flight pulses and hover levels for centered two-axis jets."""
    s = scene["env_state"]
    p = scene["env_params"]
    dt = scene["static_env_params"]["frame_skip"] * p["dt"]
    bodies = s["polygon"] + s["circle"]
    player, goal = [
        next(b for b in bodies if b["active"] and b["role"] == role) for role in (1, 2)
    ]
    dx, dy = np.abs(np.subtract(goal["position"], player["position"]))
    lift, drive = sorted(s["thruster"], key=lambda t: abs(t["rotation"] - np.pi / 2))
    assert lift["object_index"] == drive["object_index"] == player["id"]
    vertical, horizontal = (4 + t["thruster_binding"] for t in (lift, drive))
    scale = player["inverse_mass"] * p["base_thruster_power"]
    gravity = -s["gravity"][1]
    for i, track in enumerate(actions):
        variant, offset = divmod(i, 8)
        acceleration = np.zeros(HORIZON)
        if name == "l/h7_maze_1":
            # Fly below the horizontal hazards until their right edge clears.
            # Leave enough time for a weak vertical jet to reach the target.
            count = 180 + 5 * variant
            arrival = count + 18 + 4 * offset
            delay, pulse = 0, 8
            acceleration[arrival - count : arrival] = (
                2 * dy / (count * dt * (count * dt + p["dt"]))
            )
        elif name == "l/h5_flappy_bird":
            # Rise over the first column, duck below the second, then climb.
            delay, pulse = 8, 8
            arrival = 238 + 3 * variant
        else:
            # Move vertically first to avoid the stationary circular obstacle.
            delay, pulse = 46, 12
            arrival = 102 + 20 * variant
        # Semi-implicit Euler from rest during a constant horizontal launch pulse.
        speed = dx / ((arrival - delay - pulse / 2) * dt + p["dt"] / 2)
        track[delay : delay + pulse, horizontal] = speed / (
            dt * pulse * scale * drive["power"]
        )

        def transfer(begin, up, brake, height, acceleration=acceleration):
            # Two constant accelerations with zero final vertical velocity.
            v = 2 * height / ((up + brake) * dt)
            acceleration[begin : begin + up] = v / (up * dt)
            acceleration[begin + up : begin + up + brake] = -v / (brake * dt)

        if name == "l/h5_flappy_bird":
            upper = 0.29 + 0.02 * (offset % 4)
            lower = -0.78 + 0.06 * (offset // 4)
            transfer(0, 16, 6, upper)

            def cross(x, speed=speed, delay=delay, pulse=pulse):
                return round(
                    (x - player["position"][0]) / (speed * dt) + delay + pulse / 2
                )

            transfer(cross(1.965), 11, 21, lower - upper)
            transfer(cross(3.525), 40, 21, dy - lower)
        elif name.startswith("m/"):
            transfer(0, 34, 11, dy - 0.14 + 0.03 * offset)
        track[:, vertical] = (gravity + acceleration) / (scale * lift["power"])
    if actions.min() < 0 or actions.max() > 1:
        raise ValueError(f"unrealizable flight pulse in {name}")
    return "flight"


def motors(name, actions, count):
    t = np.arange(HORIZON)
    for i, a in enumerate(actions):
        block, phase = divmod(i, 8)
        sign = 1 if phase % 2 else -1
        if name.startswith("l/mjc_") or name == "l/grasp_hard":
            # Six stride periods, two travel directions and staggered joints.
            period = (10, 16, 24, 34, 48, 70)[block]
            shift = (0.125, 0.25, 0.375, 0.5)[phase // 2]
            theta = t[:, None] / period + np.arange(count) * shift
            wave = np.sin(2 * np.pi * (theta + 0.03125))
            a[:, :count] = sign * (
                wave if block % 2 else np.where(wave >= 0, 1.0, -1.0)
            )
        elif name == "l/hard_pinball":
            # Fire the two flippers together or out of phase.
            period = (6, 10, 14, 20, 28, 40)[block]
            a[:, 0] = sign * np.where((t // period) % 2, 1.0, -1.0)
            a[:, 1] = -sign * np.where(
                ((t + (phase // 2) * period // 4) // period) % 2, 1.0, -1.0
            )
        elif count == 2:
            # Drive, then trigger the arm or tip the cargo bed.
            launch = (8, 20, 32, 44, 58, 76)[block]
            a[:, 0] = (-1.0, -0.75, -1.0, 1.0)[phase // 2]
            if phase // 2 == 2:
                a[launch:, 0] = 0.4
            a[launch:, 1] = sign
        elif phase < 4:
            period = (5, 9, 15, 23, 36, 53)[block]
            wave = np.where((t // period) % 2, -1.0, 1.0)
            a[:, 0] = sign * wave * (1 if phase < 2 else 0.5)
        elif phase < 6:
            # Run-up and full reversal.
            pulse = (4, 11, 21, 34, 49, 72)[block]
            a[:, 0] = np.where(t < pulse, -sign, sign)
        else:
            # Ramp wheel speed gradually to reduce initial body pitch.
            a[:, 0] = sign * np.minimum((t + 1) / (10 + 20 * block), 1)
    return "motors"


def jets(actions, bindings):
    t = np.arange(HORIZON)
    for i, a in enumerate(actions):
        block, phase = divmod(i, 8)
        width = (1, 3, 6, 11, 18, 30)[block]
        if len(bindings) == 1:
            start = (0, 2, 5, 9, 15, 24, 37, 56)[phase]
            a[start : start + width, bindings[0]] = 1.0
        elif phase < 4:
            a[:, bindings[0]] = (t // width) % 2 == phase % 2
            a[:, bindings[1]] = 1.0 - a[:, bindings[0]] if phase < 2 else (t >= width)
        else:
            a[:, bindings[0]] = 1.0
            start = (0, 2, 5, 10)[phase - 4]
            a[start : start + width, bindings[1]] = 1.0
    return "jets"


def panel(name):
    if name not in CASES:
        raise ValueError("outside the frozen missing-example list")
    scene = load(name)
    state = scene["env_state"]
    motor = {
        j["motor_binding"]
        for j in state["joint"]
        if j["active"]
        and j["motor_on"]
        and not (j["is_fixed_joint"] or j.get("motor_auto"))
    }
    thrust = {
        4 + t["thruster_binding"]
        for t in state["thruster"]
        if t["active"] and t["power"]
    }
    a = np.zeros((N, HORIZON, 6), np.float32)
    if name in FLIGHT:
        family = flight(name, scene, a)
    elif motor:
        assert not thrust and motor == set(range(len(motor)))
        family = motors(name, a, len(motor))
    else:
        family = jets(a, sorted(thrust))
    if len({signature(x) for x in a}) != N or not np.isfinite(a).all():
        raise ValueError(f"invalid or repeated schedule for {name}")
    return a, family


def freeze(out):
    if len(CASES) != 32:
        raise ValueError("baseline membership changed")
    out.mkdir(parents=True, exist_ok=False)
    archive = out / "actions.npz"
    schedules = {}
    levels = {}
    for name in CASES:
        a, family = panel(name)
        schedules[name] = a
        levels[name] = {
            "family": family,
            "actions_sha256": signature(a),
            "level_sha256": sha(
                Path("upstream/Kinetix/kinetix/levels") / (name + ".json")
            ),
        }
    np.savez_compressed(archive, **schedules)
    write(
        out / "selection.json",
        {
            "baseline_sha256": sha(BASE),
            "schedules_sha256": sha("scripts/positive_controls.py"),
            "actions_sha256": sha(archive),
            "levels": levels,
            "count": N,
            "horizon": HORIZON,
            "purpose": "Illustrative examples on selected failure cases. Exclude from parity and learning estimates.",
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    freeze(parser.parse_args().out)
