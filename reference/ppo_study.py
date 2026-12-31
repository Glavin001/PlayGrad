"""PPO side of the efficiency comparison: Kinetix's released single-level PPO, trained in Jax2D or in NablaEngine.

python -m reference.ppo_study jax2d|nabla|nabla-demo|nabla-demo-matched|nabla-tries SCENE OUT --seed S --updates N     (Jax2D: Kinetix environment, NablaEngine: learner environment)
The recipe is the `matched` profile of scripts/kinetix_family_ppo.py: the released optimizer, batch and schedule, flat symbolic
observations, continuous controls and the authored reward scale, as NablaPO gets. Only the seed and the stopping point are arguments.
nabla-demo is nabla with training episodes that also start along a hand-written controller's winning run (playgrad/ppo_demo_starts.py).
nabla-demo-matched is nabla-demo with NablaPO's settings (playgrad/ppo_matched.py). Its policies are saved in NablaPO's format.
nabla-tries is nabla with the random pushes of NablaPO's arm `uncapped-noise-spread-tries` in training (playgrad/ppo_tries.py).
Saves OUT/dense/UPDATE.npz and OUT/ppo.json. reference/ppo_score.py plays the saves in original Kinetix.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

EVERY = 16  # save each update up to here, then every fourth. One update is 131,072 decisions


def native_paths():
    """Kinetix's own Python packages behind the learner's, which keep priority. JAX must have found its GPU before this."""
    import playgrad
    root = Path(playgrad.__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "upstream/Kinetix"))
    for venv in (Path("/opt/kinetix"), root / ".venv-kinetix"):
        if venv.exists():
            sys.path.append(str(venv / "lib/python3.12/site-packages"))
            return


def trainer(simulator, scene, seed):
    """(update, state, config, context for each call)"""
    from contextlib import nullcontext
    if simulator == "jax2d":
        from reference import kinetix_family_update as k
        make = k.make_config

        def seeded(*a):
            cfg, params, static = make(*a)
            return {**cfg, "seed": seed}, params, static
        with patch.object(k, "make_config", seeded):
            update, state, cfg = k.initialize(scene, "matched")
        assert "nablaengine" not in sys.modules
        return update, state, cfg, nullcontext
    from playgrad import native_ppo_bridge
    from playgrad.native_ppo_bridge import flax_trace_api
    from scripts import kinetix_family_ppo

    def native_ppo(scene):  # the bridge accepts nine levels. This one is added for this call only, as in playgrad/ppo_demo_starts.py
        with patch.object(kinetix_family_ppo, "LEVELS", (scene,)), patch.object(native_ppo_bridge, "LEVELS", (scene,)):
            return native_ppo_bridge.native_ppo(scene)
    if simulator == "nabla-demo":
        from playgrad.ppo_demo_starts import native_ppo
    if simulator == "nabla-demo-matched":
        from playgrad.ppo_matched import native_ppo
    if simulator == "nabla-tries":
        from playgrad.ppo_tries import native_ppo
    t = native_ppo(scene)
    t.config["seed"] = seed
    update, state = t.initialize()
    return update, state, t.config, flax_trace_api


def save(path, params):
    names = [(jax.tree_util.keystr(k), np.asarray(v)) for k, v in jax.tree_util.tree_flatten_with_path(params)[0]]
    np.savez(path, **dict(names))
    return all(np.isfinite(v).all() for _, v in names)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("simulator", choices=("jax2d", "nabla", "nabla-demo", "nabla-demo-matched", "nabla-tries"))
    p.add_argument("scene")
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--updates", type=int, required=True)
    p.add_argument("--seconds", type=float, default=1e9, help="stop at the next update after this much wall-clock")
    a = p.parse_args(argv)
    begin = time.monotonic()
    device = jax.devices()[0].device_kind
    if a.simulator != "jax2d":
        native_paths()
    update, state, cfg, scope = trainer(a.simulator, a.scene, a.seed)
    (a.out / "dense").mkdir(parents=True)
    batch = cfg["num_train_envs"] * cfg["num_steps"]
    keep = None
    if a.simulator == "nabla-demo-matched":
        from playgrad.ppo_matched import Saver
        keep = Saver(a.scene, batch)
        keep.update(state)
    write = lambda path: keep.save(path) if keep else save(path, state.train_state.params)  # noqa: E731
    write(a.out / "dense/000000.npz")
    with scope():
        t = time.monotonic()
        compiled = update.lower(state, None).compile()
        compile_s = time.monotonic() - t
        total, rows, finite = 0., [], True
        for i in range(1, a.updates + 1):
            t = time.monotonic()
            state, metric = jax.block_until_ready(compiled(state, None))
            total += time.monotonic() - t
            if keep:
                keep.update(state)
            rows.append(dict(update=i, seconds=total, **{k: float(v) for k, v in metric.items() if np.size(v) == 1 and np.isfinite(v)}))
            stop = i == a.updates or time.monotonic() - begin > a.seconds
            if i <= EVERY or i % 4 == 0 or stop:
                finite &= write(a.out / f"dense/{i:06d}.npz")
            if stop or not finite:
                break
    assert int(state.train_state.step) == i * cfg["num_minibatches"] * cfg["update_epochs"]
    report = dict(simulator=a.simulator, scene=a.scene, seed=a.seed, updates=i, decisions_per_update=batch, finite=finite,
                  schedule_updates=cfg["num_updates"], device=device, jax=jax.__version__, compile_seconds=compile_s,
                  train_seconds=total, wall_seconds=time.monotonic() - begin, history=rows)
    (a.out / "ppo.json").write_text(json.dumps(report))
    print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    main()
