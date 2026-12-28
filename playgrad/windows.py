"""Physical multi-decision probes. Numerical references are fixed before inspecting AD."""
import numpy as np

HORIZONS = (1, 4, 8, 16)
SCALES = (.01, .003, .001)
OBJECTIVES = ("selected_velocity", "native_score")


def controls(case, n=100, seed=53421):
    # One group per binding, each with n independent interior control streams.
    probes=case["probes"]
    if not probes or n<1:
        raise ValueError("Expected at least one active binding")
    rng=np.random.default_rng(seed)
    idx=np.repeat(np.arange(len(probes)),n)
    command=np.broadcast_to(np.asarray(case["probe"],np.float32),(16,len(idx),6)).copy()
    command+=rng.uniform(-.11,.11,command.shape).astype(np.float32)
    bindings=np.array([p["binding"] for p in probes])[idx]
    component=np.array([p["component"] for p in probes])[idx]
    direction=np.zeros_like(command)
    direction[:,np.arange(len(idx)),bindings]=rng.choice([-1.,1.],(16,len(idx)))
    return command,direction,bindings,component


def references(center, plus, minus, changed, h=SCALES):
    """Inputs are [scales, worlds]. No derivative is an input to scale selection."""
    if plus.shape != minus.shape or len(plus)!=len(h) or plus.shape[1:]!=center.shape:
        raise ValueError("Incompatible reference samples")
    if not all(np.isfinite(x).all() for x in (center,plus,minus)):
        raise FloatingPointError("Nonfinite response")
    fd=(plus-minus)/(2*np.asarray(h)[:,None])
    agree=np.abs(fd[1:]-fd[:-1])<=.001+.05*np.abs(fd[:-1])
    stable=agree & ~changed[:-1] & ~changed[1:]
    index=np.where(stable.any(axis=0),np.argmax(stable,axis=0),-1)
    return index,fd


def measure(index,fd,ad,changed):
    if not np.isfinite(ad).all():
        raise FloatingPointError("Nonfinite reverse pass")
    valid=index>=0
    numerical=fd[np.maximum(index,0),np.arange(len(index))]
    err=abs(ad-numerical)
    within=valid & (err<=.001+.05*abs(numerical))
    strong=valid & (abs(numerical)>.01)
    same=strong & (ad*numerical>0)
    return dict(samples=len(ad),stable=int(valid.sum()),switches=int(changed.any(axis=0).sum()),
        agreement=int(within.sum()),strong=int(strong.sum()),same_sign=int(same.sum()),
        nonzero=int((abs(ad)>1.e-7).sum()),
        p95_abs=float(np.percentile(err[valid],95)) if valid.any() else None,
        numeric_gate=bool(within.mean()>=.95 and same.sum()>=.95*strong.sum() and (abs(ad)>1.e-7).any()))


def run(engine,case,n=100):
    import jax
    import jax.numpy as jnp
    from nablapo.core.tree import tree_where
    command,direction,bindings,components=controls(case,n)
    count=len(bindings)
    initial=engine.reset(count)
    rows=jnp.arange(count)
    def trajectory(seq):
        def advance(state,action):
            updated,(_,_,pairs,dist)=engine.trace_step(state,action)
            dead=(state.event!=0)|(state.step>=engine.level.params["max_timesteps"])
            new=tree_where(dead,state,updated)
            contact=jnp.sort(jnp.where((pairs>=0)&(dist<=0),pairs,-1),axis=-1)
            signature=jnp.concatenate((new.event[:,None],jnp.where(dead[:,None],-1,contact.reshape(count,-1))),axis=-1)
            return new,(jnp.stack((new.v[rows,components],new.score)),signature)
        return jax.lax.scan(advance,initial,seq)[1]
    forward=jax.jit(trajectory)
    center,sig=jax.device_get(forward(command))
    if np.any(abs(command[:,:,:4])>=.98) or np.any((command[:,:,4:]<=.02)|(command[:,:,4:]>=.98)):
        raise ValueError("Non-interior controls")
    # A unit-length direction in the chosen binding's prefix. The suffix
    # cannot affect an earlier measurement or its derivative.
    def objective(seq,end,which):
        return trajectory(seq)[0][end,which].sum()
    reverse=jax.jit(jax.grad(objective))
    inactive=sorted(set(range(6))-set(bindings))
    saved=dict(command=command,direction=direction,bindings=bindings,components=components,center=center,signature=sig)
    result={}
    for h in HORIZONS:
        d=direction/np.sqrt(np.float32(h))
        d[h:]=0
        plus,minus,changed=[],[],[]
        for scale in SCALES:
            hi,a=jax.device_get(forward(command+scale*d))
            lo,b=jax.device_get(forward(command-scale*d))
            changed.append(((a[:h]!=sig[:h])|(b[:h]!=sig[:h])).any((0,2)))
            plus.append(hi[h-1])
            minus.append(lo[h-1])
        changed=np.array(changed)
        saved[f"switch_{h}"]=changed
        for i,what in enumerate(OBJECTIVES):
            key=f"{what}_{h}"
            index,fd=references(center[h-1,i],np.array(plus)[:,i],np.array(minus)[:,i],changed)
            gradient=np.asarray(reverse(command,h-1,i))
            ad=(gradient*d).sum((0,2))
            if not np.isfinite(gradient).all():
                raise FloatingPointError(key)
            saved.update({key+"_index":index,key+"_fd":fd,key+"_ad":ad})
            suffix=float(np.abs(gradient[h:]).max(initial=0.))
            disconnected=float(np.abs(gradient[:,:,inactive]).max(initial=0.)) if inactive else None
            record=result[key]=dict(horizon=h,objective=what,by_binding={},
                future_max=suffix,disconnected_max=disconnected)
            for channel in np.unique(bindings):
                mask=bindings==channel
                record["by_binding"][str(channel)]=measure(index[mask],fd[:,mask],ad[mask],changed[:,mask])
            if suffix>1.e-7 or (disconnected is not None and disconnected>1.e-7):
                raise ValueError("Unexpected sensitivity to inactive or future control")
    return result,saved
