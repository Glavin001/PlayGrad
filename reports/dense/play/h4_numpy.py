"""Run one frozen H4 controller using only Python and NumPy."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MANIFEST_SHA256 = "c3b6cff2a260a43952edfc20fb3a135b76c08a7d80ddab0292919bf71087719c"


def checked(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Changed export: {path.name}")
    return data


def load(name):
    """Load once. The returned function maps four relative observations to six controls."""
    actors = json.loads(checked(ROOT / "actors.json", MANIFEST_SHA256))
    choices = {f"{r['method']}-{r['seed']}": r for r in actors}
    if name not in choices:
        raise ValueError("Choose one of " + ", ".join(choices))
    row = choices[name]
    path = ROOT / name
    spec = json.loads(checked(path / "policy_spec.json", row["policy_spec_sha256"]))
    file = path / f"ckpt/actor_{row['update']:06d}.npz"
    with np.load(io.BytesIO(checked(file, row["actor_sha256"])), allow_pickle=False) as z:
        mean, var = (z[f"actor/['obs_norm'][{j}]"] for j in range(2))
        layers = [(z[f"actor/['net'][{i}][0]"], z[f"actor/['net'][{i}][1]"]) for i in range(3)]
    scale = np.sqrt(var + spec["network"]["input_norm_eps"])

    def control(observation):
        x = np.asarray(observation, dtype=np.float32)
        if x.shape != (4,) or not np.isfinite(x).all():
            raise ValueError("Expected four finite values (dx, dy, dvx, dvy)")
        x = np.clip((x - mean) / scale, -10.0, 10.0)
        for i, (weight, bias) in enumerate(layers):
            x = x @ weight + bias
            if i < 2:  # SiLU
                x = x * np.exp(-np.logaddexp(0.0, -x))
        thrust = float((np.clip(x, -1.0, 1.0)[0] + 1.0) * 0.5)
        return [0.0, 0.0, 0.0, 0.0, thrust, 0.0]

    return control


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="e.g. nablapo-92")
    parser.add_argument("observation", nargs=4, type=float, metavar="VALUE", help="dx dy dvx dvy")
    args = parser.parse_args()
    print(json.dumps(load(args.name)(args.observation), allow_nan=False))
