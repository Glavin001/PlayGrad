"""Synchronized h4 rollout and finite difference diagnostics. Host chooses FD scale before seeing AD."""
from pathlib import Path
import time
import jax
import jax.numpy as jnp
import numpy as np

from .files import read, sha
from .gpu_task import load_variants, features


def directional(engine, states, horizon):
    n = states.q.shape[0]
    steps = (.01, .003, .001)
    # Smooth interior actions. Different commands at every decision, one random
    # sequence per world. Unit perturbation in the same direction across time.
    actions = jax.random.uniform(jax.random.PRNGKey(17+horizon), (horizon, n), minval=.15, maxval=.8)
    zeros = jnp.zeros((n,2))

    def measure(delta):
        def step(s, a):
            u = jnp.zeros((n,6)).at[:,4:6].set(delta/jnp.sqrt(float(horizon)))
            s2 = engine.step(s, u.at[:,4].add(a))
            return s2, s2.event
        final, events = jax.lax.scan(step, states, actions)
        return final.q[:,0], events

    call = jax.jit(measure)
    start = time.monotonic()
    x, events = jax.block_until_ready(call(zeros))
    cold = time.monotonic()-start
    start = time.monotonic()
    repeated, _ = jax.block_until_ready(call(zeros))
    warm = time.monotonic()-start
    np.testing.assert_allclose(x, repeated, atol=1.e-5, rtol=1.e-5, equal_nan=False)
    fd, crossed = [], np.zeros(n, bool)
    for h in steps:
        offset = zeros.at[:,0].set(h)
        plus, ep = call(offset)
        minus, em = call(-offset)
        fd.append(np.asarray((plus-minus)/(2*h)))
        crossed |= np.any((np.asarray(ep)!=events) | (np.asarray(em)!=events), axis=0)
    # Prefer the widest stable pair to limit cancellation in single precision.
    stable = [np.abs(a-b) <= .001+.05*np.abs(a) for a,b in zip(fd,fd[1:])]
    reference = np.where(stable[0],fd[0],fd[1])
    valid = (stable[0] | stable[1]) & ~crossed
    grad = np.asarray(jax.jit(jax.grad(lambda u: jnp.sum(measure(u)[0])))(zeros))
    error = np.abs(grad[:,0]-reference)
    significant = valid & (np.abs(reference)>.01)
    within = valid & (error <= .001+.05*np.abs(reference))
    sign = int(np.sum(significant & (grad[:,0]*reference>0)))
    ok = (within.mean() >= .95 and sign >= .95*significant.sum() and np.isfinite(grad).all()
          and np.max(np.abs(grad[:,1])) < 1e-7 and np.mean(np.abs(grad[:,0])) > 1.e-5)
    return dict(n=n, horizon=horizon, h=steps, stable=int(valid.sum()), mode_changes=int(crossed.sum()),
                significant=int(significant.sum()), correct_sign=sign, within=int(within.sum()),
                absolute_error_p95=float(np.percentile(error,95)), disconnected_max=float(np.max(abs(grad[:,1]))),
                gradients=grad[:,0].tolist(), finite_differences=[x.tolist() for x in fd],
                cold_s=cold, warm_s=warm, decisions_per_second=n*horizon/warm, passed=bool(ok))


def development(engine, directory):
    root = Path(directory)
    states = load_variants(root, sha(root/"h4.xml"))
    rows = [directional(engine,states,h) for h in (1,4,8,16)]
    n = states.q.shape[0]
    step = jax.jit(engine.step)
    action = jnp.zeros((n,6)).at[:,4].set(jnp.linspace(.12,.75,n))
    y = step(states,action)
    perm = jax.random.permutation(jax.random.PRNGKey(19),n)
    z = step(jax.tree.map(lambda a:a[perm],states),action[perm])
    for a,b in zip(y,z):
        np.testing.assert_allclose(a[perm],b,atol=1.e-5,rtol=1.e-5,equal_nan=False)
    observation = features(y.q,y.v)
    return dict(gradients=rows, permutation_passed=True, scenes=n, model_signatures=1,
                actor_input_finite=bool(jnp.isfinite(observation).all()), cache_hit=not engine.info["built"],
                smooth_gate=all(row["passed"] for row in rows[:2]), backend=engine.backend)
