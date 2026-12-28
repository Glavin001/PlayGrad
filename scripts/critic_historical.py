"""Apply matched one-step interventions from the actual pre-update Adam and policy state."""
import argparse
from pathlib import Path

import jax
import numpy as np
from nablapo.core import checkpoint
from nablapo.core.trainer import jax_setup

from playgrad.files import read, sha, write
from scripts.critic_direction import restore
from scripts.critic_updates import regression

SOURCE = Path("reports/modal/critic-replay-001/task")
UPDATES = range(129,145)


def run(folder, batches, out):
    jax_setup()
    cfg,spec,opt,regress = regression(folder)
    with np.load(folder/"windows.npz") as z:
        tape = {k:z[k] for k in ("hist","a_pi","key","grad_a")}
    with np.load(batches) as z:
        raw = dict(z)
    if not np.array_equal(raw["update"],list(UPDATES)):
        raise ValueError("Expected recorded transition batches 129 to 144")
    out.mkdir(parents=True,exist_ok=True)
    summary = []
    for k,u in enumerate(UPDATES):
        before = folder/f"ckpt/full_{u-1:06d}.npz"
        after = folder/f"ckpt/full_{u:06d}.npz"
        previous = restore(before,spec,cfg)[0]
        actual = restore(after,spec,cfg)[0]
        state = checkpoint.restore(checkpoint.read(before)[0],"opt_targets",opt.init(previous))
        window = {key:v[u-1] for key,v in tape.items()}
        np.testing.assert_array_equal(window["key"],raw["key"][k])
        actors = dict(base=previous,actual=actual,norm_only=dict(previous,obs_norm=actual["obs_norm"]),
                      weights_only=dict(actual,obs_norm=previous["obs_norm"]))
        grad = raw["grad_a"][k].astype(np.float32)
        reward = raw["grad_reward"][k].astype(np.float32)
        recorded = window["grad_a"]
        if grad.shape!=recorded.shape or grad.shape!=reward.shape:
            raise ValueError("Unexpected gradient shape")
        stats = dict(update=u,grad_max_error=float(np.max(abs(recorded-grad))),
                     hist_max_error=float(np.max(abs(window["hist"]-raw["hist"][k]))),
                     action_max_error=float(np.max(abs(window["a_pi"]-raw["a_pi"][k]))),
                     sign_switches=int(np.sum(grad*reward<0)),steps={})
        # Change the action gradient only. Keep exact policy targets' base values, replay keys
        # and feature tape. The normalizer is a function of the pre-update trajectory.
        for name,g in (("recorded",recorded),("full",grad),("reward",reward),("opposite",-grad)):
            changed,loss = regress(previous,state,g,window["hist"],window["a_pi"][...,0],
                                   np.int32(u-1),window["key"])
            actors[name] = dict(changed,obs_norm=actual["obs_norm"])
            diff = jax.tree.leaves(jax.tree.map(lambda a,b:np.asarray(a)-np.asarray(b),
                                                actual["net"],changed["net"]))
            stats["steps"][name] = dict(max_weight_error=max(float(abs(x).max()) for x in diff),
                                        loss=float(loss))
        dest = out/f"actors_{u:06d}.npz"
        checkpoint.save(dest,actors,dict(update=u))
        stats.update(sha256=sha(dest),before=sha(before),after=sha(after))
        summary.append(stats)
    write(out/"steps.json",dict(batch_sha256=sha(batches),windows_sha256=sha(folder/"windows.npz"),
                                 rows=summary,arms=list(actors)))
    print(len(summary),"actor steps",max(r["grad_max_error"] for r in summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("batches",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run(SOURCE,args.batches,args.out)
