"""Player-1 seeded triangular control response, separate from the gameplay RNG."""

from math import isfinite, sqrt

from playgrad.craft import Stream

MOVE = ("move_scale",)
DRIVE = ("drive_scale",)
LOOK = ("look_gain_scale",)
CHANNELS = {
    "base_2d_aim": (),
    "base_2d_aim_arena": MOVE,
    "base_2d_arcade_planar": MOVE,
    "base_2d_drive_lane_collect": MOVE + DRIVE,
    "base_2d_drive_planar_wasd": DRIVE,
    "base_2d_platform": MOVE + ("jump_scale",),
    "base_2d_ui_crafting": (),
    "base_3d_aim": LOOK,
    "base_3d_combat_arena": LOOK + MOVE + ("jump_scale",),
    "base_3d_drive": DRIVE + ("turn_scale",),
    "base_3d_drive_lane": MOVE + DRIVE,
    "base_3d_duel": LOOK + MOVE,
    "base_3d_duel_precision": LOOK + MOVE,
    "base_3d_melee_arena": LOOK + MOVE,
    "base_3d_movement": LOOK + MOVE,
    "base_3d_navigate_chase": LOOK + MOVE,
}


def stable_hash(text):
    value = 2166136261
    for c in text.encode("ascii"):
        value = ((value ^ c) * 16777619) & 0xFFFFFFFF
    return value


def response(game, seed, options):
    opts = dict(options)
    profile = opts.pop("control_response_profile", "default")
    if profile not in ("default", "perturbed"):
        raise ValueError("invalid control response profile")
    master = opts.pop("control_response_seed", stable_hash(f"{seed}__control_response"))
    if type(master) is not int or not 0 <= master < 2**32:
        raise ValueError("control response seed must be uint32")
    scales = {}
    for channel in CHANNELS[game]:
        half = 0.2
        if channel == "jump_scale":
            half = 0.025
        if channel == "move_scale":
            half = {"base_2d_platform": 0.05, "base_3d_navigate_chase": 0.1}.get(
                game, 0.2
            )
        low, high = 1 - half, 1 + half
        value = opts.pop("control_" + channel, None)
        if value is None:
            if profile == "default":
                continue
            u = Stream(master ^ stable_hash(channel)).random()
            value = (
                low + sqrt(u * (high - low) * (1 - low))
                if u < (1 - low) / (high - low)
                else high - sqrt((1 - u) * (high - low) * (high - 1))
            )
        if (
            type(value) not in (int, float)
            or not isfinite(value)
            or not low <= value <= high
        ):
            raise ValueError(f"{channel} must be in [{low},{high}]")
        scales[channel] = value
    if opts:
        raise ValueError(f"unsupported Player-1 options {sorted(opts)}")
    return scales
