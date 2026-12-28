"""Instrument the unchanged upstream target optimizer and retain paired h4 snapshots."""
from contextlib import contextmanager
from pathlib import Path
import shutil
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import optax
from nablapo.core import checkpoint, targets
from playgrad.files import write
from scripts import native_trial

PROBES = (32, 64, 96, *range(120, 165, 4), 192, 224, 256)
PAIRS = tuple(range(1,257))


def instrument(factory, report):
    def make(cfg, horizon, n, clip, decay, scale, apply, opt, *args, **kwargs):
        if cfg.update_rms_clip > 0:
            raise ValueError("Diagnostic supports the native h4 target optimizer only")

        def record(grads, state, params):
            inner, index, norms = state
            delta, new = opt.update(grads, inner, params)
            return delta, (new, index+1, norms.at[index].set(optax.tree.norm(grads)))

        measured = optax.GradientTransformation(opt.init, record)
        inner = factory(cfg, horizon, n, clip, decay, scale, apply, measured, *args, **kwargs)

        def update(actor, buf, grad_a, outs, key, steps=None):
            state = buf["opt"], jnp.int32(0), jnp.zeros(steps or cfg.steps)
            new, buf, loss, stats = inner(actor, dict(buf, opt=state), grad_a, outs, key, steps)
            opt_state, _, norms = buf["opt"]
            tape = {k:outs[k] for k in ("r","done","term","v2","cobs_pre","cobs","a_pi","index")}
            tape.update(grad_a=grad_a, key=jax.random.key_data(key), hist=outs["hist"].astype(jnp.float32))
            tape.update({"term_"+k:v for k,v in outs["terms"].items()})
            jax.debug.callback(report, buf["it"], optax.tree.norm(grad_a), norms, loss, tape, ordered=True)
            return new, dict(buf, opt=opt_state), loss, stats

        return update
    return make


@contextmanager
def observe(out, pairs=PAIRS):
    rows = []
    windows = []
    archive = out/"paired"
    save = checkpoint.save

    def retain(path, trees, meta):
        save(path, trees, meta)
        if path.name.startswith("full_") and meta["update"] in pairs:
            archive.mkdir(exist_ok=True)
            shutil.copyfile(path, archive/path.name)

    def log(it, action, parameter, loss, tape):
        windows.append({k:np.array(v, copy=True) for k,v in tape.items()})
        rows.append(dict(update=int(it), action_gradient_l2=float(action),
                         regression_gradient_l2=np.asarray(parameter).tolist(),
                         regression_loss=float(loss)))

    with patch.object(targets, "make_update", instrument(targets.make_update, log)), \
            patch.object(checkpoint, "save", retain):
        yield
        jax.effects_barrier()
    if [r["update"] for r in rows] != list(range(1, max(pairs)+1)):
        raise RuntimeError("Expected one gradient observation per update")
    for u in pairs:
        src = archive/f"full_{u:06d}.npz"
        arrays, meta = checkpoint.read(src)
        if meta["update"] != u or not {"actor", "critic", "cnorm"} <= set(checkpoint.names(arrays)):
            raise RuntimeError("Incomplete checkpoint pair")
        src.replace(out/"ckpt"/src.name)
    archive.rmdir()
    np.savez_compressed(out/"windows.npz", **{k:np.stack([w[k] for w in windows]) for k in windows[0]})
    write(out/"gradients.json", dict(rows=rows, paired_updates=pairs, direction_updates=PROBES,
          action_gradient_l2="Norm at entry to the action-target builder after window VJP processing",
          regression_gradient_l2="Actor parameter gradient norm before each regression optimizer step"))


def run(out, *, smaller_rate=False):
    learn = native_trial.learn

    def frequent(args):
        settings = ["run.full_ckpt_every=1" if x.startswith("run.full_ckpt_every=") else x for x in args]
        if smaller_rate:
            settings.append("learner.targets.lr=0.0006")
        return learn(settings)

    with observe(out), patch.object(native_trial, "learn", frequent):
        native_trial.run("nablapo", out)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--smaller-rate",action="store_true")
    args = p.parse_args()
    run(args.out, smaller_rate=args.smaller_rate)
