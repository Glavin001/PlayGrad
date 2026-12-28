"""Export the untouched Kinetix reset at full and configured RL resolution."""

import sys
import time
from functools import lru_cache
from pathlib import Path

import jax
import kinetix.environment  # noqa: F401  initialize registration before the pixel renderer
import numpy as np
from kinetix.render.renderer_pixels import make_render_pixels
from kinetix.util.saving import load_from_json_file
from PIL import Image

from playgrad.files import read, write


@lru_cache(maxsize=12)
def build(params, fixed):
    return jax.jit(make_render_pixels(params, fixed))


def export(root):
    index = {}
    start = time.monotonic()
    for name in read("locks/inventory.json")["kinetix"]:
        state, fixed, params = load_from_json_file(name)
        record = {}
        for label, scale in [("native", 1), ("rl", fixed.downscale)]:
            render = build(params, fixed.replace(downscale=scale))
            rgb = np.asarray(render(state)).transpose((1, 0, 2))[::-1]
            path = root / f"{label}/kinetix/{name}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.rint(rgb).astype(np.uint8)).save(path)
            record[label] = list(rgb.shape)
        index["kinetix/" + name] = record
        if len(index) % 10 == 0:
            print(
                len(index),
                round(time.monotonic() - start, 2),
                build.cache_info(),
                flush=True,
            )
    write(root / "original.json", index)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
