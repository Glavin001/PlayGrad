"""Independent Kinetix holdout. Requires the pinned Kinetix environment."""
from pathlib import Path

import jax
import numpy as np
from kinetix.util.saving import load_from_json_file

from reference.kinetix_matrix_long import runner
from scripts.kinetix_fidelity_cases import LEVELS, holdout


if __name__ == "__main__":
    root = Path("runs/kinetix-fidelity/original")
    for name in LEVELS:
        initial, fixed, params = load_from_json_file(name)
        actions = holdout(name)
        done, won, reward, xy = jax.device_get(runner(fixed)(initial, actions, params))
        if not np.isfinite(xy).all() or not np.isfinite(reward).all() or not (done.sum(1) == 1).all():
            raise ValueError(name)
        moving = np.r_[initial.polygon.active & (initial.polygon.inverse_mass > 0),
                       initial.circle.active & (initial.circle.inverse_mass > 0)]
        dst = root/(name+".npz")
        dst.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(dst, xy=xy[:, :, moving], actions=actions,
                            steps=done.argmax(1)+1, success=won.any(1))
        print("Captured", name, flush=True)
