"""Capture a batch of native decisions for the pinned KinetixEnv replay process."""
import jax
import jax.numpy as jnp
import numpy as np

from playgrad.kinetix_tape import concatenate, from_gpu


def capture(sim, destination, horizon=96):
    """Use only public controls. Preserve both contact snapshots per decision."""
    level=sim.level
    if not 1 <= horizon <= level.params["max_timesteps"]:
        raise ValueError("Invalid trace horizon")
    controls=jnp.float32([[0]*6,[0,0,0,0,.25,0],[1,-1,1,-1,1,0],[-1,1,-1,1,0,1]])
    step=jax.jit(sim.trace_step)
    state=sim.reset(len(controls))
    saved=[]
    labels=[]
    prev=None
    for _ in range(horizon):
        after,trace=step(state,controls)
        old,new,fields=jax.device_get((state,after,trace))
        tape=from_gpu(level,old,np.asarray(controls),*fields,previous=prev)
        prev=tape["active_pairs"][:,-1]
        live=old.event==0
        saved.append({k:x[live] if x.ndim else x for k,x in tape.items()})
        labels.append(dict(expected_event=new.event[live], expected_reward=new.reward[live],
                           expected_last_distance=new.distance[live], stream=np.flatnonzero(live)))
        if (new.event!=0).all():
            break
        state=jax.tree.map(lambda a,b:jnp.where((state.event==0).reshape((-1,)+(1,)*(a.ndim-1)),b,a),state,after)
    packed=concatenate(saved)
    expected={k:np.concatenate([r[k] for r in labels]) for k in labels[0]}
    np.savez_compressed(destination,**packed,**expected)
    return dict(decisions=len(packed["action"]),substeps=int(np.prod(packed["poses"].shape[:2])),
                active_contact_rows=int(packed["active_pairs"].any(axis=(1,2,3)).sum()),
                wins=int((expected["expected_event"]==1).sum()),
                hazards=int((expected["expected_event"]==-1).sum()))


def verify(tape, original, *, max_timesteps):
    """Compare the hard outcomes and native score on the same physical rows."""
    if not original["input_contacts_known"].all():
        raise ValueError("Unknown input contacts")
    np.testing.assert_array_equal(original["event"],tape["expected_event"])
    np.testing.assert_array_equal(original["steps"],tape["step"]+1)
    ended=tape["expected_event"]!=0
    timeout=tape["step"]+1>=max_timesteps
    np.testing.assert_array_equal(original["done"],ended | timeout)
    np.testing.assert_array_equal(original["success"],tape["expected_event"]==1)
    np.testing.assert_array_equal(original["truncated"],timeout & ~ended)
    result=dict(decisions=len(tape["action"]),output_fields=sorted(k for k in original if k.startswith("obs_")),
                wins=int((original["event"]==1).sum()),hazards=int((original["event"]==-1).sum()))
    for name in ("reward","last_distance"):
        observed=original[name]
        expected=tape["expected_"+name]
        np.testing.assert_allclose(observed,expected,atol=1e-5,rtol=1e-6,equal_nan=False)
        result[name+"_max_abs"]=float(abs(observed-expected).max())
    return result
