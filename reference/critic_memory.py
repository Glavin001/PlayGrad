"""Does a run's saved critic still rate the winning way above what its policy does now? Original Kinetix, CPU, no training.

python -m reference.critic_memory LEVEL WINNER.npz SNAPSHOT.npz...          (environment .venv-kinetix)
WINNER.npz is a dense/ save whose averaged policy wins LEVEL. SNAPSHOT.npz is a snap/ or ckpt/full_* save, which holds a critic and the policy
of that moment. Printed: the true discounted worth of the winning run, what the critic says there and on the policy's own run, and the
8-decision score (reward plus critic, what training climbs) of the winner's commands minus that of the policy's own. Below zero: training is
told to keep its own way.
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from reference.original import load_from_json_file
from reference.command_values import GAMMA, critic
from reference.stability_score import act, load
name,winner,snaps=sys.argv[1],sys.argv[2],sys.argv[3:]
level,fixed,params=load_from_json_file(name); env=make_kinetix_env(ActionType.CONTINUOUS,ObservationType.SYMBOLIC_FLAT,None,params,fixed,auto_reset=False)
def roll(p,s,n):
    def body(c,_):
        s,o,live=c; o2,t,r,d,i=env.step(jax.random.PRNGKey(0),s,act(p,o).reshape(-1),params)
        return (t,o2,live&~d),(s,o,r*live,live,i["GoalR"]&d&live)
    return jax.lax.scan(body,(s,env.get_obs(s),True),None,n)
full=jax.jit(lambda p: roll(p,level,256)); near=jax.jit(jax.vmap(lambda p,s: roll(p,s,8),(None,0)))
win=load(winner,"actor"); _,(ws,wo,wr,wl,wg)=full(win); nw=int(wl.sum()); print("winning run: goal",bool(wg.any()),"after",nw)
ret=np.zeros(nw+1); wr=np.asarray(wr)
for t in range(nw-1,-1,-1): ret[t]=wr[t]+GAMMA*ret[t+1]
at=list(range(0,nw,8)); print("true worth on the winning run at",at,ret[at].round(2).tolist())
for f in snaps:
    v, now = critic(f), load(f, "actor")
    _, (hs, ho, _, hl, hg) = full(now)
    n = int(hl.sum())
    print("\n" + f, "| policy now: goal", bool(hg.any()), "after", n, "| critic on the winning run", [round(v(wo[t]), 2) for t in at],
          "| critic on its own run", [round(v(ho[t]), 2) for t in range(0, n, max(1, n // 8))])
    def look(p, ss):
        c, (_, _, r, _, _) = near(p, ss)
        return (np.asarray(r)*GAMMA**np.arange(8)).sum(1) + np.asarray(c[2])*GAMMA**8*np.array([v(x) for x in c[1]])
    for label, ss, idx in (("on the winning run", ws, at), ("on its own run", hs, list(range(0, n - 8, max(1, n//8))))):
        pick = jax.tree.map(lambda x: x[jnp.array(idx)], ss)
        print("   8-decision score", label, "winner's commands minus its own:", (look(win, pick) - look(now, pick)).round(3).tolist())
