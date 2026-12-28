"""Standalone NumPy controller for two native RGB schemas.

Copy this file and actor.npz. Construct Actor(path, "h4") or Actor(path, "aim")
and call the object once per native decision with one HWC RGB uint8 frame.
Call reset() on episode boundaries. No game packages or side inputs required.
"""

import json
import sys

import numpy as np

SHAPE = {"h4": (125, 125, 3), "aim": (126, 224, 3)}
WIDTH = 9
LAG = 5
INPUT = WIDTH * 3 + 2
HIDDEN = 64
SHAPES = {
    "encoder": (INPUT, HIDDEN),
    "bias": (HIDDEN,),
    "head": (HIDDEN, 3),
    "offset": (3,),
}


def moments(rgb):
    """Compact color-opponent spatial pooling, identical for both viewports."""
    b, h, w, _ = rgb.shape
    result = np.empty((b, 3, 3), np.float32)
    for c in range(3):
        plane = rgb[..., c]
        other = np.maximum(rgb[..., (c + 1) % 3], rgb[..., (c + 2) % 3])
        mask = (plane > 128) & (plane.astype(np.int16) > other + np.int16(50))
        # Sum projections instead of materializing x,y grids at screen resolution.
        cx, cy = mask.sum(1, dtype=np.float32), mask.sum(2, dtype=np.float32)
        count = cx.sum(1)
        result[:, c, 0] = (cx @ np.linspace(-1, 1, w, dtype=np.float32)) / np.maximum(
            count, 1
        )
        result[:, c, 1] = (cy @ np.linspace(-1, 1, h, dtype=np.float32)) / np.maximum(
            count, 1
        )
        result[:, c, 2] = count / (count + 0.005 * w * h)
    return result.reshape(b, WIDTH)


class History:
    def __init__(self, schema):
        if schema not in SHAPE:
            raise ValueError("unknown schema")
        self.schema = schema
        self.reset()

    def reset(self):
        self.initial = None
        self.recent = []

    def encode(self, rgb):
        if (
            rgb.ndim != 4
            or rgb.dtype != np.uint8
            or rgb.shape[1:] != SHAPE[self.schema]
        ):
            raise ValueError("Expected native RGB uint8 frames in schema resolution")
        current = moments(rgb)
        if self.initial is None:
            self.initial = current
        if current.shape != self.initial.shape:
            raise ValueError("reset before changing batch size")
        # A gallery click immediately replaces its target, so only H4 uses motion features.
        physics = self.schema == "h4"
        full = physics and len(self.recent) == LAG
        lag = self.recent.pop(0) if full else self.initial
        if physics:
            self.recent.append(current)
        return np.concatenate(
            (
                current,
                self.initial if physics else current,
                5 * (current - lag) if physics else np.zeros_like(current),
                np.tile(np.float32([1 if physics else -1, float(full)]), (len(rgb), 1)),
            ),
            1,
        )


def forward(params, x):
    z = np.tanh(x @ params["encoder"] + params["bias"])
    return z, z @ params["head"] + params["offset"]


class Actor:
    def __init__(self, path, schema):
        with np.load(path, allow_pickle=False) as z:
            self.params = {k: z[k] for k in SHAPES}
        for k, p in self.params.items():
            if (
                p.shape != SHAPES[k]
                or p.dtype != np.float32
                or not np.isfinite(p).all()
            ):
                raise ValueError("invalid actor weights")
        self.history = History(schema)
        self.reset()

    def reset(self):
        self.history.reset()

    def batch(self, rgb):
        x = self.history.encode(rgb)
        _, y = forward(self.params, x)
        if self.history.schema == "h4":
            actions = np.zeros((len(rgb), 6), np.float32)
            actions[:, 4] = np.clip(0.5 * (y[:, 0] + 1), 0.0, 1.0)
            return actions
        # Original browser reset retains the previous pointer location.
        # Use documented normalized absolute controls for this schema.
        target = np.rint(np.clip((y[:, :2] + 1) * 500, 0, 1000)).astype(np.int32)
        return np.column_stack([target, (y[:, 2] > 0).astype(np.int32)])

    def __call__(self, rgb):
        return self.batch(np.asarray(rgb)[None])[0].tolist()


def serve(path, schema, batch):
    actor = Actor(path, schema)
    size = batch * int(np.prod(SHAPE[schema]))
    src = sys.stdin.buffer
    print("ready", flush=True)
    while opcode := src.read(1):
        if opcode == b"R":
            actor.reset()
        elif opcode == b"F":
            rgb = np.frombuffer(src.read(size), np.uint8).reshape(batch, *SHAPE[schema])
            print(json.dumps(actor.batch(rgb).tolist(), allow_nan=False), flush=True)
        else:
            raise ValueError("unknown input")


if __name__ == "__main__":
    serve(sys.argv[1], sys.argv[2], int(sys.argv[3]))
