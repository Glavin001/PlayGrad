"""NumPy-only runner for exported, normalized SiLU MLPs. No simulator imports."""
from pathlib import Path
import json
import numpy as np


def load(run, update, *, raw=False):
    run = Path(run)
    net = json.loads((run/"policy_spec.json").read_text())["network"]
    if (net["family"], net["goal_dim"], net["activation"], net["norm"], net["input_norm"]) != (
            "mlp", 0, "silu", "none", True):
        raise ValueError("Unsupported actor")
    with np.load(run/f"ckpt/actor_{update:06d}.npz", allow_pickle=False) as z:
        mean, var = (z[f"actor/['obs_norm'][{i}]"] for i in range(2))
        layers = [[z[f"actor/['net'][{i}][{j}]"] for j in range(2)] for i in range(len(net["hidden"])+1)]
    scale = np.sqrt(var+net["input_norm_eps"])
    if not all(np.isfinite(a).all() for a in [mean, scale, *sum(layers, [])]) or np.any(scale <= 0):
        raise ValueError("Invalid policy weights")

    def predict(obs):
        x = np.asarray(obs, dtype=np.float32)
        if x.shape[-1] != net["hist_dim"] or not np.isfinite(x).all():
            raise ValueError("Invalid actor observation")
        x = np.clip((x-mean)/scale, -10., 10.)
        for i, (w, b) in enumerate(layers):
            x = x@w+b
            if i+1 < len(layers):
                x = x*np.exp(-np.logaddexp(0., -x))
        return x if raw else np.clip(x, -1., 1.)
    return predict
