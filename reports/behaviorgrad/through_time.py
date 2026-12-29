"""How should a run be scored when a program is differentiated through time? The run-up task under 72 variations, 12 students each.
From the repository root, about four minutes: JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/through_time.py

Each line: task, where games start, how unmet conditions add up, whether distances are scaled by range, which moments count,
whether gradients pass a change of stage, then how many of 12 students ever won, and how many won in each of the last 20 of 300 updates.
"""
import functools
import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax

import behaviorgrad as bg
from behaviorgrad import number
from behaviorgrad.programs.run_up import JustGo, RunUp

WORST, STUDENTS, UPDATES, TIME, GAMES = number.lack, 12, 300, 40, 32


def total(path, scaled): return functools.reduce(lambda a, f: a + f[0].lack(f[1], scaled), path.asked, 0)


def run(program, anywhere, join, scaled, moment, cut):
    number.lack = lambda path, _=True: (total if join == "sum" else WORST)(path, scaled)
    b = bg.Batch(program)
    one = b.pack([b.task.start()] * GAMES)

    def init(key):
        keys, sizes = jax.random.split(key, 2), (b.width, 32, 1)
        return [(jax.random.normal(k, (m, n)) / math.sqrt(m), jnp.zeros(n)) for k, m, n in zip(keys, sizes, sizes[1:])]

    def act(params, x):
        for w, c in params:
            x = jnp.tanh(x @ w + c)
        return x

    def starts(key):
        k = jax.random.split(key, 3)
        free = dict(x=jax.random.uniform(k[0], (GAMES,), minval=-2, maxval=0.), v=jax.random.uniform(k[1], (GAMES,), minval=-2, maxval=2),
                    stage=jax.random.randint(k[2], (GAMES,), 0, b.win))
        real = jnp.arange(GAMES) < (GAMES // 2 if anywhere else GAMES)
        return {q: jnp.where(real, one[q], free[q]) for q in free}

    def play(params, s, key, noise):
        def go(s, k):
            a = act(params, b.see(s))
            new = b.step(s, jnp.clip(a + noise * jax.random.normal(k, a.shape), -1, 1), None)
            if cut:
                changed = new["stage"] != s["stage"]
                new = {q: jnp.where(changed, jax.lax.stop_gradient(v), v) if v.dtype == jnp.float32 else v for q, v in new.items()}
            return new, (b.ahead(new), new["stage"] == b.win)
        _, (left, won) = jax.lax.scan(go, s, jax.random.split(key, TIME))
        return dict(best=left.min(0), last=left[-1], mean=left.mean(0))[moment].mean(), won.any(0)

    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(.01))

    @jax.jit
    def learn(key):
        params = init(key)

        def go(c, k):
            params, held = c
            k1, k2 = jax.random.split(k)
            step, held = opt.update(jax.grad(play, has_aux=True)(params, starts(k1), k2, .1)[0], held)
            return (optax.apply_updates(params, step), held), play(params, {q: v[:1] for q, v in one.items()}, k2, 0.)[1][0]
        return jax.lax.scan(go, (params, opt.init(params)), jax.random.split(key, UPDATES))[1]
    won = np.asarray(jax.vmap(learn)(jax.random.split(jax.random.key(0), STUDENTS)))
    return int(won.any(1).sum()), int(won[:, -20:].all(1).sum())


if __name__ == "__main__":
    for program, anywhere, join, scaled, moment, cut in itertools.product((RunUp, JustGo), (True, False), ("worst", "sum"), (True, False), ("best", "last", "mean"), (False, True)):
        if program is RunUp or not cut:  # with one stage there is nothing to cut
            won, kept = run(program, anywhere, join, scaled, moment, cut)
            print(program.__name__, "anywhere" if anywhere else "start", join, "scaled" if scaled else "raw", moment, "cut" if cut else "through", won, kept, flush=True)
