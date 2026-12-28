"""Compare continuous local sensitivities with the real Player-1 CPU forward paths."""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from playgrad import aim, aim2d, runtime
from playgrad.files import read, write
from playgrad.player_controls import CHANNELS
from playgrad.player_gradients import (
    CAMERAS,
    CURSORS,
    aim_path,
    camera_path,
    cursor_path,
    drive_path,
    gallery_path,
)
from playgrad.threed.drive import drive_delta
from scripts.player_gradient_forward import forward_signatures

HORIZONS = (1, 4, 8, 16)
SCALES = (0.01, 0.003, 0.001)
GALLERY = "base_2d_aim"
AIM = "base_3d_aim"
MOVE = "base_3d_movement"
POINTER = "base_2d_ui_crafting"
RELAXED = "drive_delta"
REPRESENTATIVE = (GALLERY, AIM, MOVE, POINTER, "base_3d_duel_precision", RELAXED)
MEASURES = ("state", "observation", "native_reward")
SEED = 42
REPORT = Path("reports/player-gradients.json")


def scenario(game, horizon, n, seed):
    rng = np.random.default_rng(seed)
    if game == RELAXED:
        init = np.array([1.0, 0.2, 0.25], np.float32)
        z = rng.uniform([-0.6, 0.2, 0.02], [0.6, 0.8, 0.22], size=(n, horizon, 3))
    else:
        init = runtime.reset("player1/" + game, SEED)
        z = rng.uniform(-0.018, 0.018, size=(n, horizon, 2))
        if game == GALLERY:
            # End the last decision at an off-center point well inside the real target.
            angle = rng.uniform(-np.pi, np.pi, n)
            offset = init["radius"] * 0.57 * np.column_stack([np.cos(angle), np.sin(angle)])
            dest = (np.asarray(init["target"]) + offset - init["cursor"]) / aim2d.SIZE
            z[:, -1] = dest - z[:, :-1].sum(axis=1)
        if game == AIM:
            # A final shot. Alternate clear hits and clear misses. The hit
            # respawns the target before measuring the final projection.
            offset = rng.uniform(-0.04, 0.04, (n, 2))
            offset[::2, 0] += 0.16
            dest = (np.asarray(init["target"]) + offset - init["view"]) / aim.GAIN
            z[:, -1] = dest - z[:, :-1].sum(axis=1)
    directions = rng.standard_normal(z.shape)
    directions /= np.linalg.norm(directions, axis=(1, 2))[:, None, None]
    return init, z.astype(np.float32), directions.astype(np.float32)


def replay(game, start, commands):
    """Evaluate the public immutable CPU transitions, with no JAX tracer inputs."""
    if game != RELAXED and (start["terminated"] or start["truncated"]):
        raise ValueError("The recorded episode has ended")
    signatures, counts = [], []
    s = start
    if game == RELAXED:
        for command in commands:
            s = drive_delta(*s, *map(float, command))
            signatures.append((math.hypot(s[0], s[1]) >= 4.63, abs(s[2]) >= math.pi - 0.001))
            counts.append(0)
        return (s[0] / 4.63, math.sin(s[2]), 0.0), signatures, counts
    for t, delta in enumerate(commands):
        x, y = (float(v) * 1000 for v in delta)
        action = {
            "type": "game_step_action",
            "id": "control",
            "duration_ms": 200,
            "mouse": {"mode": "relative", "dx": x, "dy": y},
        }
        if game == MOVE:
            action["key_hold"] = ["s" if t % 2 else "w"]
        if game in (AIM, GALLERY):
            action = [x, y, int(t == len(commands) - 1)]
        before = s
        s = runtime.step("player1/" + game, before, action)
        if s["terminated"] or s["truncated"]:
            raise ValueError("Unexpected episode end, do not differentiate across reset")
        count = 0
        if game in CAMERAS:
            low, high, _ = CAMERAS[game]
            if game == MOVE:
                # Each accepted movement tick is exactly 0.1 units at this
                # difficulty. Rejected ticks cause no translation.
                distance = math.hypot(s["x"] - before["x"], s["z"] - before["z"])
                count = round(distance * 10)
                if not 0 <= count <= 12 or abs(distance - 0.1 * count) > 1e-7:
                    raise ValueError("Incompatible movement branch")
            sig = (
                s["pitch"] <= low,
                s["pitch"] >= high,
                abs(s["yaw"] - before["yaw"]) > math.pi,
                count,
                s.get("visible"),
                s.get("blocked"),
                s["score"],
            )
        elif game == AIM:
            sig = (
                abs(s["view"][1]) >= 1.1,
                abs(s["view"][0] - before["view"][0]) > math.pi,
                s["projection"][2] > 0,
                s["hits"],
            )
        else:
            point = s["pointer" if game == POINTER else "cursor"]
            sig = tuple((p <= 0, p >= limit) for p, limit in zip(point, CURSORS.get(game, aim2d.SIZE)))
            sig += (s.get("hits"), s.get("target_id"))
        counts.append(count)
        signatures.append(sig)
    if game == AIM:
        values = s["view"][1], s["projection"][0] / 960
    elif game == MOVE:
        values = s["x"] / 8, math.sin(s["yaw"]) * math.cos(s["pitch"])
    elif game in CAMERAS:
        values = s["pitch"], math.sin(s["yaw"])
    else:
        point = s["pointer" if game == POINTER else "cursor"]
        values = np.asarray(point) / CURSORS.get(game, aim2d.SIZE)
    return (*values, s["score"] - start["score"]), signatures, counts


def measurement(game, start, horizon):
    if game == AIM:
        init = aim.Aim(
            *(aim.U(start[k]) if k == "rng" else jnp.asarray(start[k]) for k in aim.Aim._fields)
        )
    elif game == GALLERY:
        with jax.enable_x64():
            arrays = aim2d.arrays(start)
        init = jax.tree.map(lambda a: a.astype(jnp.float32) if a.dtype == np.float64 else a, arrays)

    def value(z, counts):
        if game == GALLERY:
            fired = jnp.arange(horizon) == horizon - 1
            states = gallery_path(init, z, fired.astype(jnp.int32))
            cursor = states["cursor"][-1] / jnp.array(aim2d.SIZE)
            return jnp.stack((*cursor, states["score"][-1] - init["score"]))
        if game == AIM:
            path = aim_path(init, z, jnp.arange(horizon) == horizon - 1)
            s = jax.tree.map(lambda x: x[-1], path)
            return jnp.stack((s.view[1], aim.project(s)[0] / 960, s.hits.astype(jnp.float32)))
        if game in CAMERAS:
            if game == MOVE:
                keys = jnp.asarray([[(-1.0) ** i, 0.0] for i in range(horizon)])
                yaw, pitch, x, _ = camera_path(game, start, z, counts, keys)[-1]
                return jnp.stack((x / 8, jnp.sin(yaw) * jnp.cos(pitch), 0.0))
            yaw, pitch, _, _ = camera_path(game, start, z)[-1]
            return jnp.stack((pitch, jnp.sin(yaw), 0.0))
        if game == RELAXED:
            vx, _, angle = drive_path(start, z)[-1]
            return jnp.stack((vx / 4.63, jnp.sin(angle), 0.0))
        pair = cursor_path(game, start, z)[-1] / jnp.asarray(CURSORS[game])
        return jnp.stack((*pair, 0.0))

    return value


def references(game, start, inputs, directions):
    centers, counts, slopes, branches = [], [], [], []
    for u, v in zip(inputs, directions, strict=True):
        center, trace, accepted = replay(game, start, u)
        centers.append(center)
        counts.append(accepted)
        fd, switch = [], []
        for h in SCALES:
            a, sa, _ = replay(game, start, u + h * v)
            b, sb, _ = replay(game, start, u - h * v)
            fd.append((np.asarray(a) - b) / (2 * h))
            switch.append(sa != trace or sb != trace)
        slopes.append(fd)
        branches.append(switch)
    return np.asarray(centers), np.asarray(counts), np.asarray(slopes), np.asarray(branches)


def choose(slopes, branches):
    """Lock the first adjacent stable FD pair before evaluating any autodiff."""
    smooth = ~(branches[:, :-1] | branches[:, 1:])
    agreement = abs(np.diff(slopes, axis=1)) <= 0.001 + 0.05 * abs(slopes[:, 1:])
    ok = smooth[..., None] & agreement
    return np.where(ok.any(axis=1), ok.argmax(axis=1), -1)


def stats(fd, ad, selected):
    if not np.isfinite(ad).all():
        raise FloatingPointError("Non-finite derivative on a real trajectory")
    usable = selected >= 0
    exact = fd[np.arange(len(fd)), np.maximum(selected, 0)]
    error = abs(ad - exact)
    close = error <= 0.001 + 0.05 * abs(exact)
    strong = usable & (abs(exact) > 0.01)
    wrong = strong & (np.sign(exact) != np.sign(ad))

    def ratio(values, mask):
        return float(values[mask].mean()) if mask.any() else None

    return {
        "stable": int(usable.sum()),
        "unavailable": int((~usable).sum()),
        "chosen_counts": [int((selected == i).sum()) for i in range(2)],
        "within": ratio(close, usable),
        "sign": ratio(~wrong, strong),
        "strong": int(strong.sum()),
        "wrong": int(wrong.sum()),
        "p95_abs": float(np.percentile(error[usable], 95)) if usable.any() else None,
        "finite": int(np.isfinite(ad).sum()),
        "nonzero": int((abs(ad) > 1e-7).sum()),
        "max_abs_ad": float(abs(ad).max()),
        "p95_abs_ad": float(np.percentile(abs(ad), 95)),
        "variance": float(ad.var()),
    }


def run(game, horizon, n, seed):
    start, u, v = scenario(game, horizon, n, seed)
    base, counts, fd, switched = references(game, start, u, v)
    selected = choose(fd, switched)
    f = measurement(game, start, horizon)

    def probe(x, direction, branch):
        return jax.jvp(lambda z: f(z, branch), (x,), (direction,))

    compute = jax.jit(jax.vmap(probe))
    center, derivative = map(np.asarray, compute(u, v, counts))
    # Orthogonal physical channel: pitch does not drive horizontal navigation,
    # cursor y does not change x, and steering's final angle ignores last throttle.
    mute = np.zeros_like(u)
    channel = 0 if game in CAMERAS and game != MOVE or game == AIM else 1
    mute[:, -1, channel] = 1
    output = 1 if game == RELAXED else 0
    disconnected = float(abs(np.asarray(compute(u, mute, counts)[1])[:, output]).max())
    signals = {}
    for k, field in enumerate(MEASURES):
        if k == 2 and game not in (AIM, GALLERY):
            continue  # Event score has no continuous path in these kernels.
        signals[field] = stats(fd[:, :, k], derivative[:, k], selected[:, k])
    gap = np.max(abs(center - base), axis=0)
    keep = 3 if game in (AIM, GALLERY) else 2
    return {
        "count": n,
        "seed": seed,
        "horizon": horizon,
        "branch_changes": switched.sum(axis=0).tolist(),
        "max_forward_error": float(gap[:keep].max()),
        "disconnected_max": disconnected,
        "native_reward_nonzero": int((base[:, 2] != 0.0).sum()),
        "signals": signals,
    }


def panel():
    out = {}
    for i, game in enumerate(
        (*REPRESENTATIVE, *(g for g in (*CAMERAS, *CURSORS) if g not in REPRESENTATIVE))
    ):
        count = 128 if game in REPRESENTATIVE else 4
        out[game] = {}
        for horizon in HORIZONS:
            rows = run(game, horizon, count, 851340 + i * 100 + horizon)
            out[game][str(horizon)] = rows
            print(
                game,
                horizon,
                rows["branch_changes"],
                [(v["stable"], v["within"], v["sign"]) for v in rows["signals"].values()],
                flush=True,
            )
        write("runs/player-gradients/panel.json", out)
    return out


def gallery_step_test(fraction, count=128):
    """Ascent, opposite and equal-norm random steps on the actual reward."""
    game = GALLERY
    start = runtime.reset("player1/" + game, SEED)
    rng = np.random.default_rng(3701)
    phase = rng.uniform(-np.pi, np.pi, count)
    offset = fraction * start["radius"] * np.column_stack([np.cos(phase), np.sin(phase)])
    x = ((np.asarray(start["target"]) + offset - start["cursor"]) / aim2d.SIZE).astype(np.float32)
    f = measurement(game, start, 1)
    grad = jax.grad(lambda u: f(u[None], jnp.zeros(1))[2])
    g = np.asarray(jax.jit(jax.vmap(grad))(x))
    norm = np.linalg.norm(g, axis=-1)
    if not np.isfinite(norm).all() or not np.all(norm > 0):
        raise FloatingPointError("Detached or non-finite precision reward")
    direction = g / norm[:, None]
    random = rng.standard_normal(x.shape).astype(np.float32)
    random /= np.linalg.norm(random, axis=-1, keepdims=True)

    def scores(z):
        return np.array([replay(game, start, a[None])[0][2] for a in z])

    baseline = scores(x)
    step = 0.003
    result = {
        "count": count,
        "initial_radius_fraction": fraction,
        "step": step,
        "median_norm": float(np.median(norm)),
        "p95_norm": float(np.percentile(norm, 95)),
        "max_norm": float(norm.max()),
        "variance": float(norm.var()),
        "all_finite_nonzero": True,
        "mean_score": float(baseline.mean()),
    }
    for key, d in (("gradient", direction), ("random", random), ("opposite", -direction)):
        z = x + step * d
        after = scores(z)
        gain = after - baseline
        result[key] = {
            "mean_change": float(gain.mean()),
            "wrong_fraction": float((gain < 0).mean()),
            "zero_fraction": float((gain == 0).mean()),
            "switched": int(((after > 0) != (baseline > 0)).sum()),
            "saturated": int((abs(z) >= 1).any(axis=1).sum()),
        }
    return result


def hard_cases():
    """Switches recorded by the public port, outside all smooth denominators."""
    task = "player1/" + GALLERY
    s = runtime.reset(task, SEED)
    offset = (np.asarray(s["target"]) - s["cursor"]) / aim2d.SIZE * 1000
    moved = runtime.step(task, s, [*offset, 0])
    clicks = {
        "miss": runtime.step(task, s, [-1000, -1000, 1])["reward"],
        "wait": runtime.step(task, s, [0, 0, 0])["reward"],
        "aim_first": moved["reward"],
        "delayed": runtime.step(task, moved, [0, 0, 1])["reward"],
    }
    task = "player1/" + AIM
    s = runtime.reset(task, SEED)
    edge = (np.asarray(s["target"]) - s["view"] + [0.081, 0.0]) / aim.GAIN
    sides = (-0.003, 0.003)
    shot = [runtime.step(task, s, [*((edge + [v, 0]) * 1000), 1])["reward"] for v in sides]
    s = runtime.reset("player1/" + MOVE, SEED)
    parallel = dict(s, x=7.57, z=-1.0, yaw=math.pi / 2 + math.acos(0.95), pitch=0.0)
    wall = [replay(MOVE, parallel, [[d, 0.0]])[2][0] for d in sides]
    clamp = [replay(MOVE, dict(s, pitch=1.049), [[0.0, d]])[1][0][1] for d in sides]
    blocked = dict(s, x=0.0, z=-5.60, yaw=0.0, pitch=0.0, goal=[0.0, -7.4])
    value, _, counts = replay(MOVE, blocked, [[0.0, 0.0]])
    derivative = jax.grad(lambda v: measurement(MOVE, blocked, 1)(v, counts)[0])
    sensitivity = float(jnp.linalg.norm(derivative(jnp.zeros((1, 2)))))
    # Keep the fleeing target on a clear street along +X, exactly at the FOV edge.
    chase = "base_3d_navigate_chase"
    s = dict(
        runtime.reset("player1/" + chase, SEED),
        x=12.0,
        z=4.0,
        yaw=math.pi / 4,
        target=[16.0, 4.0],
        fleeing=False,
        heading=0.0,
        turn=2.0,
    )
    visible = [replay(chase, s, [[d, 0.0]])[1][0][4] for d in sides]
    return {
        "clicks": clicks,
        "deltas": sides,
        "angular_hit_reward": shot,
        "wall_accepted_ticks": wall,
        "pitch_clamp": clamp,
        "visibility": visible,
        "obstacle": {"reward": value[2], "accepted_ticks": counts[0], "position_gradient": sensitivity},
    }


def classify(game):
    """Inventory of native action support on the default variant."""
    discrete = {
        "classification": "discrete",
        "controls": "keys",
        "score": "event",
        "stop": "native keyboard decisions",
    }
    if game in (GALLERY, AIM):
        return {
            "classification": "piecewise autodiff",
            "controls": "relative mouse",
            "discrete": "click, hold where supported, hit, respawn",
            "state": "cursor x / width" if game == GALLERY else "pitch",
            "observation": "cursor y / height" if game == GALLERY else "projected target x / 960",
            "score": "native hit precision" if game == GALLERY else "event",
            "stop": "before pixels, binary outcomes and reset",
        }
    if game in CURSORS:
        return {
            "classification": "piecewise autodiff",
            "controls": "relative mouse",
            "discrete": "click, keys where supported",
            "state": "cursor x / width",
            "observation": "cursor y / height",
            "score": "event",
            "stop": "before slots, shot selection, NPCs and pixel rounding",
        }
    if game in CAMERAS:
        move = game == MOVE
        return {
            "classification": "piecewise autodiff",
            "controls": "relative mouse",
            "discrete": "keys, buttons where supported",
            "state": "x / 8" if move else "pitch",
            "observation": "sin(yaw) cos(pitch)" if move else "sin(yaw)",
            "score": "event",
            "stop": (
                "fixed accepted movement ticks, before contact changes and goal events"
                if move
                else "camera only, before translation, NPCs, combat and visibility"
            ),
        }
    return discrete


def gates(probes):
    def check(game, row):
        if row["disconnected_max"] != 0:
            return False
        for signal, metrics in row["signals"].items():
            minimum = 100 if game in REPRESENTATIVE else 1
            if metrics["stable"] < minimum or metrics["within"] < 0.95:
                return False
            if game == AIM and signal == "native_reward":
                if metrics["nonzero"]:
                    return False
                continue
            if not metrics["nonzero"] or metrics["sign"] is None or metrics["sign"] < 0.95:
                return False
        return True

    return {g: {h: check(g, r) for h, r in rows.items()} for g, rows in probes.items()}


def report(probes):
    signatures = forward_signatures(legacy_clock=True)
    if signatures != read("reports/player-gradients-forward.json"):
        raise ValueError("3D forward state drift since camera geometry extraction")
    if forward_signatures() != read("reports/player-duration/native-forward.json"):
        raise ValueError("3D forward state drift since paused duration conformance")
    native = {g: classify(g) for g in CHANNELS}
    if {g for g in native if native[g]["classification"] != "discrete"} != set(probes) - {RELAXED}:
        raise ValueError("Native task coverage drift")
    result = {
        "probes": probes,
        "gate": gates(probes),
        "native": native,
        "relaxed": {
            "game": "base_3d_drive",
            "kernel": RELAXED,
            "classification": "piecewise autodiff on relaxed inputs",
            "controls": "steer, throttle, brake",
            "state": "vx / 4.63",
            "observation": "sin(angle)",
            "score": "unsupported",
            "stop": "one 60 Hz kernel per step, before road projection, collision and checkpoint",
        },
        "forward_3d_match": True,
        "objective": [gallery_step_test(f) for f in (0.57, 0.99)],
        "events": hard_cases(),
        "horizons": HORIZONS,
        "scales": SCALES,
        "initial_seed": SEED,
        "representatives": REPRESENTATIVE,
        "backend": jax.default_backend(),
    }
    write(REPORT, result)
    return result


if __name__ == "__main__":
    report(panel())
