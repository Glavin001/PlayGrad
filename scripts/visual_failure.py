"""Rerun the original closed-loop Jax2D panel and inspect the first outcome gap."""

import argparse
import hashlib
from pathlib import Path

import jax
import numpy as np
from PIL import Image

from playgrad.files import read, write
from scripts.visual_client import actor
from scripts.visual_physics import Worlds
from scripts.visual_release import lines


def replay(folder):
    index = read(folder / "evaluation.json")["h4"]["first_event_difference"]
    if index is None:
        return
    native = Path("reports/visual-native")
    rows = lines(native / "h4-actor.jsonl")
    local = lines(folder / "h4.jsonl")[index]
    assert (rows[index]["gap"], rows[index]["vx"]) == (local["gap"], local["vx"])
    n = len(rows)
    env = Worlds()
    state = env.reset(
        np.array([r["gap"] for r in rows]), np.array([r["vx"] for r in rows])
    )
    hashes = [hashlib.sha256() for _ in rows]
    live = np.ones(n, bool)
    samples = []
    with actor(native, "h4", n) as (act, _):
        for t in range(env.limit):
            rgb = np.asarray(env.render(state))
            actions = np.float32(act(rgb.tobytes()))
            frame = folder / f"port-case-{t}.png"
            if frame.exists() and live[index]:
                Image.fromarray(rgb[index]).save(folder / f"native-case-{t}.png")
                port = np.asarray(Image.open(frame))
                samples.append(
                    {
                        "time": t,
                        "rgb_mae": float(np.abs(rgb[index].astype(int) - port).mean()),
                        "native_thrust": float(actions[index, 4]),
                        "port_thrust": local["actions"][t],
                    }
                )
            state, _, done, event, _ = env.advance(state, actions, live)
            done, event = jax.device_get((done, event))
            for i in np.flatnonzero(live):
                hashes[i].update(rgb[i].tobytes())
                assert round(float(actions[i, 4]), 7) == rows[i]["actions"][t]
                if done[i]:
                    assert (
                        int(event[i]) == rows[i]["event"] and t + 1 == rows[i]["steps"]
                    )
            live &= ~done
            if not live.any():
                break
    assert not live.any()
    for i, h in enumerate(hashes):
        assert h.hexdigest() == rows[i]["rgb_sha256"]
    write(
        folder / "failure.json",
        {"index": index, "verified_native_episodes": n, "samples": samples},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    replay(p.parse_args().out)
