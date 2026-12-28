"""Diagnose the saved NVIDIA H4 policy on Linux CPU without training or CUDA."""
from pathlib import Path
from types import SimpleNamespace
import math
import jax
import jax.numpy as jnp
import numpy as np
import optax

from playgrad import ppo
from playgrad.files import read, sha, write
from playgrad.gpu_task import ThrustControl, load_variants
from playgrad.inference import load
from playgrad.physics import Thrust

PPO = Path("reports/modal/h4-ppo-001/task")


def audit_loss():
    """Independent NumPy forward-sum GAE and central differences of the clipped objective."""
    rng = np.random.default_rng(90210)
    shape = (9, 4)
    r,v,v2 = rng.normal(size=(3,*shape))
    term,timeout = np.zeros(shape,bool),np.zeros(shape,bool)
    term[3,0]=term[7,3]=True
    timeout[0,1]=timeout[6,2]=True
    gamma,lam=.99,.95
    adv = np.zeros(shape)
    for t,k in np.ndindex(shape):
        for i in range(t,len(r)):
            adv[t,k] += (gamma*lam)**(i-t)*(r[i,k]-v[i,k]+(0 if term[i,k] else gamma*v2[i,k]))
            if term[i,k] or timeout[i,k]:
                break
    impl = np.asarray(ppo.gae(*map(jnp.array,(r,v,v2,term,timeout)),gamma,lam)[0])
    sig = .09
    old = rng.normal(size=shape)
    action = old + sig*rng.normal(size=shape)
    mean = old + .08*rng.normal(size=shape)
    raw_adv = adv
    adv = (adv-adv.mean())/math.sqrt(adv.var()+1e-8)

    def density(mu):
        return np.exp(-.5*((action-mu)/sig)**2)/(sig*math.sqrt(2*math.pi))

    def ref(mu):
        ratio = density(mu)/density(old)
        return -np.mean(adv*np.where(adv>=0,np.minimum(ratio,1.2),np.maximum(ratio,.8)))

    def ll(mu):
        return ppo.gaussian(jnp.asarray(action[...,None]),mu[...,None],jnp.array([math.log(sig)]))[0]
    before = ll(jnp.asarray(old))
    actual,grad=jax.value_and_grad(lambda mu:ppo.clipped_loss(ll(mu),before,jnp.asarray(adv),.2))(jnp.asarray(mean))
    fd=np.zeros_like(mean)
    h=1.e-6
    for index in np.ndindex(shape):
        e=np.zeros_like(mean)
        e[index]=h
        fd[index]=(ref(mean+e)-ref(mean-e))/(2*h)
    return dict(gae_max_abs=float(np.max(abs(impl-raw_adv))),
                old_logp_max_abs=float(np.max(abs(np.asarray(before)-np.log(density(old))))),
                policy_loss_abs=abs(float(actual)-float(ref(mean))), mean_gradient_max_abs=float(np.max(abs(fd-grad))))


def observations(sim):
    resets = [sim.reset()] + [sim.reset(g) for g in np.linspace(.55,1.55,32)]
    def obs(s):
        return np.concatenate([np.subtract(s[k][:2],s[k][6:8]) for k in ("q","v")])
    trajectory = [obs(s) for u in (0,.25,1) for s in sim.episode(u)]
    return np.float32([obs(s) for s in resets]), np.float32(trajectory)


def actor_audit():
    sim = Thrust()
    fresh, trajectory = observations(sim)
    cfg=ppo.Options(**read(PPO/"config.json")["ppo"])
    env=ThrustControl(SimpleNamespace(scene=sim.scene),load_variants(Path("fixtures"),sha("fixtures/h4.xml")))
    opt=optax.chain(optax.clip_by_global_norm(cfg.grad_clip),optax.adam(cfg.lr))
    template=ppo.initial(env,90,cfg,opt)
    rows={}
    for step in (0,32,64):
        path=PPO/f"ckpt/full_{step:06d}.npz"
        run=ppo.restore(path,template,step)
        norm=run["norm"]
        state=run["state"]
        exported=load(PPO,step,raw=True)
        entry=rows[step]=dict(sha256=sha(path), obs_mean=norm[0].tolist(), obs_std=jnp.sqrt(norm[1]).tolist(),
            norm_count=float(norm[2]), current_step=state.scene.step.tolist(), reset_ids=state.index.tolist())
        for name, obs in [("fresh",fresh),("fixed",trajectory),("collected_state",np.asarray(state.residual))]:
            mean,values=map(np.asarray,ppo.predictions(run["params"],norm,jnp.asarray(obs)))
            raw = exported(obs)
            pred = load(PPO,step)(obs)
            np.testing.assert_allclose(raw,mean,rtol=2e-5,atol=5e-6)
            np.testing.assert_allclose(pred,np.clip(mean,-1,1),rtol=2e-5,atol=5e-6)
            entry[name]=dict(n=len(raw),max_raw_error=float(abs(raw-mean).max()),
                max_clipped_error=float(abs(pred-np.clip(mean,-1,1)).max()),
                raw_first=float(raw[0,0]), first_thrust=float((pred[0,0]+1)/2),
                raw_range=[float(raw.min()),float(raw.max())], value_mean=float(values.mean()),
                saturated=int((abs(raw)>=1).sum()), obs_mean=obs.mean(axis=0).tolist())
        print(step,entry["fresh"], entry["collected_state"]["saturated"], flush=True)
    return rows


def effort():
    result={}
    for method in ("ppo","shac","nablapo"):
        path=Path(f"reports/modal/h4-{method}-001/task")
        before,after=[read(path/f"nabla_cuda-{label}.json") for label in ("initial","trained")]
        common=[(x,y) for x,y in zip(before,after,strict=True) if x["event"]==y["event"]==1]
        def measure(rows):
            return dict(thrust=float(np.mean([sum(x["actions"]) for x in rows])),
                        squared=float(np.mean([np.dot(x["actions"],x["actions"]) for x in rows])),
                        decisions=float(np.mean([len(x["actions"]) for x in rows])))
        result[method]=dict(common_wins=len(common), means=[measure(rows) for rows in zip(*common)],
                            trained_failures=[dict(gap=x["gap"],event=x["event"],steps=len(x["actions"])) for x in after if x["event"]!=1])
    return result


if __name__ == "__main__":
    loss=audit_loss()
    print(loss,flush=True)
    assert max(loss.values())<1e-4
    write("reports/ppo-audit.json",dict(loss=loss, actors=actor_audit(), effort=effort(),
          scope="Linux CPU replay of saved L4 weights. Independent NumPy fixed-batch test, no new fitting."))
