"""Native Jax2D RGB observation, successful control search and final episodes."""

import hashlib
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.render.renderer_pixels import make_render_pixels_rl
from kinetix.util.saving import load_from_json_file
from PIL import Image

from playgrad.files import write
from playgrad.visual_loop import LAG, History
from scripts.visual_client import actor

LEVEL = "s/h4_thrust_aim"
CANDIDATES = np.linspace(0, 1, 21, dtype=np.float32)
CAP = 32


def panel(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.65, 1.45, n), rng.uniform(-0.8, 0.8, n)


class Worlds:
    def __init__(self):
        initial, fixed, params = load_from_json_file(LEVEL)
        env = make_kinetix_env(
            ActionType.CONTINUOUS,
            ObservationType.SYMBOLIC_FLAT,
            None,
            params,
            fixed,
            auto_reset=False,
        )
        original = env.compute_reward_info

        def event(s, m):
            value, info = original(s, m)
            return value, dict(info, event=value)

        env.compute_reward_info = event
        self.limit = params.max_timesteps
        x = initial.polygon.position[4, 0]
        self.gap = float(x - initial.circle.position[1, 0])

        def reset(gap, speed):
            pos = initial.circle.position.at[1, 0].set(x - gap)
            velocity = initial.polygon.velocity.at[4, 0].set(speed)
            return initial.replace(
                circle=initial.circle.replace(position=pos),
                polygon=initial.polygon.replace(velocity=velocity),
            )

        def advance(s, action, active):
            _, nxt, reward, done, info = env.step(
                jax.random.PRNGKey(0), s, action, params
            )
            kept = jax.tree.map(lambda a, b: jnp.where(active, a, b), nxt, s)
            return kept, reward, done, info["event"], info["GoalR"]

        render = make_render_pixels_rl(params, fixed)

        def rgb(s):
            # Upstream arrays are [world X, world Y, channel] with +Y upwards.
            pixels = render(s).image.transpose((1, 0, 2))[::-1]
            return jnp.rint(255 * pixels).astype(jnp.uint8)

        self.reset = jax.jit(jax.vmap(reset))
        self.advance = jax.jit(jax.vmap(advance))
        self.render = jax.jit(jax.vmap(rgb))

    def demos(self, out, gaps, speeds):
        start = time.monotonic()
        initial = self.reset(gaps, speeds)
        n = len(gaps)
        search = np.zeros((len(CANDIDATES), n), bool)
        steps = 0

        # Vary one scalar after a short common approach. Neither trajectories
        # nor labels come from the named evaluation level or parity fixtures.
        def step(s, strength, t, live):
            a = np.zeros((n, 6), np.float32)
            a[:, 4] = 0.5 if t < LAG else strength
            state, _, done, _, goal = self.advance(s, a, live)
            return state, a, np.asarray(done), np.asarray(goal)

        for i, v in enumerate(CANDIDATES):
            live = np.ones(n, bool)
            state = initial
            for t in range(CAP):
                steps += int(live.sum())
                state, _, done, goal = step(state, v, t, live)
                search[i] |= live & goal
                live &= ~done
                if not live.any():
                    break
        valid = search.any(0)
        # Select the observed successful action closest to the center of
        # the successful actions. Do not label failures as demonstrations.
        center = (CANDIDATES @ search) / np.maximum(1, search.sum(0))
        diff = np.abs(CANDIDATES[:, None] - center[None])
        choice = CANDIDATES[np.where(search, diff, np.inf).argmin(0)]
        state = initial
        history = History("h4")
        live = valid.copy()
        frames, labels = [], []
        digest = hashlib.sha256()
        for t in range(CAP):
            rgb = np.asarray(self.render(state))
            features = history.encode(rgb)
            state, a, done, goal = step(state, choice, t, live)
            frames.append(features[live])
            digest.update(rgb[live].tobytes())
            labels.append(2 * a[live, 4] - 1)
            if np.any(live & done & ~goal):
                raise RuntimeError("Non-reproducible training rollout")
            live &= ~done
            if not live.any():
                break
        if live.any() or not valid.any():
            raise RuntimeError("Incomplete successful rollout")
        x = np.concatenate(frames)
        y = np.concatenate(labels)
        np.savez(out / "h4-labels.npz", x=x, y=y)
        metrics = {
            "candidates": CANDIDATES.tolist(),
            "prefix_decisions": LAG,
            "prefix_thrust": 0.5,
            "search_horizon": CAP,
            "search_steps": steps,
            "starts": n,
            "solved": int(valid.sum()),
            "examples": len(y),
            "rgb_sha256": digest.hexdigest(),
            "elapsed": time.monotonic() - start,
        }
        print("Jax2D demonstrations", metrics, flush=True)
        write(out / "search.json", metrics)

    def evaluate(self, out, gaps, speeds, kind):
        start = time.monotonic()
        n = len(gaps)
        state = self.reset(gaps, speeds)
        live = np.ones(n, bool)
        rows = [
            {
                "gap": float(g),
                "vx": float(v),
                "named": i == 0,
                "actions": [],
                "return": 0.0,
            }
            for i, (g, v) in enumerate(zip(gaps, speeds, strict=True))
        ]
        checks = [hashlib.sha256() for _ in rows]
        captures = []
        with actor(out, "h4", n, "initial" if kind == "initial" else "actor") as (
            act,
            times,
        ):
            for t in range(self.limit):
                tick = time.perf_counter()
                if kind != "frozen_frame" or t == 0:
                    rgb = np.asarray(self.render(state))
                a = np.float32(act(rgb.tobytes()))
                captures.append(1000 * (time.perf_counter() - tick))
                if kind == "actor" and t in (0, 5, 10, 15, 20, 25):
                    Image.fromarray(rgb[0]).save(out / f"h4-{t}.png")
                state, reward, done, event, goal = self.advance(state, a, live)
                reward, done, event, goal = jax.device_get((reward, done, event, goal))
                for idx in np.flatnonzero(live):
                    row = rows[idx]
                    row["actions"].append(round(float(a[idx, 4]), 7))
                    row["return"] += float(reward[idx])
                    checks[idx].update(rgb[idx].tobytes())
                    if done[idx]:
                        if goal[idx] != (event[idx] == 1) or (
                            not event[idx] and t + 1 != self.limit
                        ):
                            raise RuntimeError("unexpected outcome")
                        row.update(
                            event=int(event[idx]),
                            steps=t + 1,
                            rgb_sha256=checks[idx].hexdigest(),
                        )
                live &= ~done
                if not live.any():
                    break
        if live.any():
            raise RuntimeError("incomplete native episode")
        with (out / f"h4-{kind}.jsonl").open("w") as stream:
            for row in rows:
                print(json.dumps(row, allow_nan=False), file=stream)
        test = rows[1:]
        metrics = {
            "episodes": len(test),
            "successes": sum(r["event"] == 1 for r in test),
            "hazards": sum(r["event"] == -1 for r in test),
            "timeouts": sum(r["event"] == 0 for r in test),
            "mean_return": float(np.mean([r["return"] for r in test])),
            "test_decisions": sum(r["steps"] for r in test),
            "named_event": rows[0]["event"],
            "named_return": rows[0]["return"],
            "batch_rgb_to_command_ms_p95": float(np.percentile(captures, 95)),
            "batch_actor_rpc_ms_p95": float(np.percentile(times, 95)),
            "elapsed": time.monotonic() - start,
        }
        print("Jax2D", kind, metrics, flush=True)
        return metrics


def main(out, n, training):
    from scripts.visual_fit import train

    worlds = Worlds()
    worlds.demos(out, *panel(training, 314159))
    train(out)
    gaps, speeds = panel(n, 721531)
    outcomes = {}
    for kind in ("initial", "frozen_frame", "actor"):
        outcomes[kind] = worlds.evaluate(
            out, np.r_[worlds.gap, gaps], np.r_[0, speeds], kind
        )
    write(out / "h4.json", outcomes)


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
