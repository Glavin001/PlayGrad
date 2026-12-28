"""Standalone NumPy student. Copy this file and student.npz anywhere.

policy = load("student.npz")
command = policy("player1/base_2d_aim", rgb)

The only observation is a uint8 96x96 RGB frame. The caller selects a control
schema. No simulator, labels, inventory, target coordinates or RNG are loaded.
For the recipe schema the public request tile is centered above five rows of
three tiles, 32x16 pixels each. All other images are full-frame resizes.
"""

from pathlib import Path

import numpy as np

THRUST = "kinetix/s/h4_thrust_aim"
AIM = "player1/base_3d_aim"
GALLERY = "player1/base_2d_aim"
BOOK = "player1/base_2d_ui_crafting"
TASKS = (THRUST, AIM, GALLERY, BOOK)
WIDTH = 3 * 12 + 8 * 16


def describe(rgb, *, book=False):
    """Generic visual descriptors per frame or tile, then one shared learned encoder.

    Color-opponent pooling gives area, position and color-weighted position
    for each primary channel. A contrast-normalized 8x16 thumbnail preserves
    shape when color is uninformative, e.g. the lettering on a button.
    """
    if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[1:] != (96, 96, 3):
        raise ValueError("Expected NHWC RGB uint8 frames at 96x96")
    if book:
        title = rgb[:, :16, 32:64, None, :].reshape(-1, 1, 16, 32, 3)
        cards = (
            rgb[:, 16:].reshape(-1, 5, 16, 3, 32, 3).transpose(0, 1, 3, 2, 4, 5).reshape(-1, 15, 16, 32, 3)
        )
        views = np.concatenate([title, cards], 1).reshape(-1, 16, 32, 3)
    else:
        views = rgb
    images = views.astype(np.float32) / 255
    n, h, w, _ = images.shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (x + 0.5) * 2 / w - 1
    y = (y + 0.5) * 2 / h - 1
    flat = images.reshape(n, -1, 3)
    moments = []
    for ch in range(3):
        other = np.maximum(images[..., (ch + 1) % 3], images[..., (ch + 2) % 3])
        c = images[..., ch]
        mask = np.maximum(0, c - other) ** 2 * np.maximum(c - 0.65, 0)
        area = mask.sum((1, 2))
        weight = mask / (area[:, None, None] + 1e-7)
        pool = np.stack([weight, x * weight, y * weight], 1).reshape(n, 3, -1)
        moments.extend(
            [
                np.stack([area / (area + 1), pool[:, 1].sum(-1), pool[:, 2].sum(-1)], 1),
                (pool @ flat).reshape(n, -1),
            ]
        )
    gray = images.mean(-1).reshape(n, 8, h // 8, 16, w // 16).mean((2, 4)).reshape(n, -1)
    gray -= gray.mean(-1, keepdims=True)
    gray /= np.maximum(np.linalg.norm(gray, axis=1, keepdims=True), 0.01)
    scale = 3 if book else 0.1
    return np.concatenate([*moments, scale * gray], 1).reshape(len(rgb), -1, WIDTH)


def forward(p, x, xp=np):
    """Same parameters and arithmetic for JAX fitting and NumPy deployment."""
    z = xp.tanh(x @ p["encoder"] + p["bias"])
    if x.shape[1] == 16:
        q = z[:, 0] @ p["query"]
        k = z[:, 1:] @ p["key"]
        return (q[:, None] * k).sum(-1)
    return z[:, 0] @ p["commands"] + p["offset"]


def decode(task, values):
    if task == BOOK:
        return {"kind": "book_entry", "index": int(np.argmax(values))}
    if task == THRUST:
        return [0, 0, 0, 0, float(np.clip(0.5 * (values[0] + 1), 0, 1)), 0]
    if task in (AIM, GALLERY):
        # The two aim tasks share a pointer head. Separate small residuals
        # calibrate camera rotation vs screen-space cursor motion.
        j = 3 if task == AIM else 5
        delta = values[1:3] + 0.25 * values[j : j + 2]
        dx, dy = np.rint(np.clip(500 * delta, -1000, 1000)).astype(int)
        return [int(dx), int(dy), 1]
    raise ValueError("Unknown action schema")


def load(path):
    shapes = {
        "encoder": (WIDTH, 64),
        "bias": (64,),
        "commands": (64, 7),
        "offset": (7,),
        "query": (64, 32),
        "key": (64, 32),
    }
    with np.load(Path(path), allow_pickle=False) as data:
        params = {k: data[k] for k in shapes}
    for k, p in params.items():
        if p.dtype != np.float32 or p.shape != shapes[k] or not np.isfinite(p).all():
            raise ValueError("Invalid visual policy weights")

    def predict(task, rgb):
        return decode(task, forward(params, describe(np.asarray(rgb)[None], book=task == BOOK))[0])

    return predict
