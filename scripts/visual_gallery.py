"""Original default-viewport Player-1 Gym, CPU Chromium, 200 ms commands."""

import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path

from PIL import Image
from player1.gym import GymEnv

from playgrad.files import write
from scripts.visual_client import actor

SIZE = (224, 126)
HORIZON = 4
GAME = "base_2d_aim"


def command(x, y, click):
    action = {
        "type": "game_step_action",
        "id": "control",
        "duration_ms": 200,
        "mouse": {"mode": "absolute", "x": x, "y": y},
    }
    if click:
        action["mouse_click"] = {"button": "left"}
    return action


def demo(obs):
    # Accessible only to the training labeler. Test decisions never read info.
    g = obs.info["state"]["game_state"]
    target = g["entities"][0]
    x, y = target["x"] / 1138, target["y"] / 640
    return [2 * x - 1, 2 * y - 1, 1], [round(1000 * x), round(1000 * y), 1]


def resized(obs):
    return obs.image.resize(SIZE, Image.Resampling.BOX)


async def collect(out, count):
    start = time.monotonic()
    labels = []
    with (out / "gallery.rgb").open("wb") as stream:
        async with GymEnv(GAME) as env:
            for seed in range(314000, 314000 + count):
                obs = await env.reset(seed=seed, options={"difficulty": 3})
                for _ in range(HORIZON):
                    stream.write(resized(obs).tobytes())
                    label, action = demo(obs)
                    obs = await env.step(command(*action))
                    if obs.reward < 1 or obs.terminated or obs.truncated:
                        raise ValueError("unverified click label")
                    labels.append(label)
    write(out / "gallery-labels.json", labels)
    print("Gallery native labels", len(labels), time.monotonic() - start, flush=True)


async def evaluate(out, count):
    metrics = {}
    with (out / "gallery.jsonl").open("w") as log:
        async with GymEnv(GAME) as env:
            for kind in ("initial", "actor"):
                start = time.monotonic()
                hits = scores = 0
                perfect = 0
                captures = []
                with actor(out, "aim", 1, kind) as (act, times):
                    for seed in range(720000, 720000 + count):
                        obs = await env.reset(seed=seed, options={"difficulty": 3})
                        act()
                        episode = []
                        tick = time.perf_counter()
                        for t in range(HORIZON):
                            frame = resized(obs)
                            raw = frame.tobytes()
                            decision = act(raw)[0]
                            if t > 0:
                                captures.append((time.perf_counter() - tick) * 1000)
                            if seed == 720000 and kind == "actor":
                                frame.save(out / f"gallery-{t}.png")
                            tick = time.perf_counter()
                            obs = await env.step(command(*decision))
                            if obs.terminated or obs.truncated:
                                raise ValueError("unexpected native termination")
                            r = obs.reward
                            episode.append(
                                {
                                    "rgb": hashlib.sha256(raw).hexdigest(),
                                    "action": decision,
                                    "reward": r,
                                }
                            )
                            hits += int(r > 0)
                            scores += r
                        perfect += int(all(s["reward"] > 0 for s in episode))
                        print(
                            json.dumps({"seed": seed, "kind": kind, "steps": episode}),
                            file=log,
                        )
                metrics[kind] = {
                    "episodes": count,
                    "decisions": count * HORIZON,
                    "hits": hits,
                    "all_hit": perfect,
                    "mean_return": scores / count,
                    "capture_size": obs.image.size,
                    "native_step_to_command_ms_p95": sorted(captures)[
                        int(0.95 * len(captures))
                    ],
                    "actor_rpc_ms_p95": sorted(times)[int(0.95 * len(times))],
                    "elapsed": time.monotonic() - start,
                }
                print("Gallery native", kind, metrics[kind], flush=True)
    write(out / "gallery.json", metrics)


if __name__ == "__main__":
    mode, out, count = sys.argv[1:]
    asyncio.run((collect if mode == "collect" else evaluate)(Path(out), int(count)))
