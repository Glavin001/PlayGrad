"""EXPERIMENTAL. Half of the new training games start somewhere along a game the learner has won by itself.

No hint from outside: only games that began at the level's normal start and were won during this training count. Until there is one, nothing
changes. Level, physics, reward and learner are untouched. The learner's loop calls `update` after every window and `mix` whenever it
refreshes its pool of starting states (playgrad/stability/arms.py, `tries-own-wins`).
"""
import json
from pathlib import Path

import jax
import jax.numpy as jnp

WINS, PER_UPDATE = 64, 16  # the newest 64 won games. At most 16 are added per update


def init(rows, limit, horizon):
    """rows: compact states of all games. Every game's states at its window starts so far, and the won games."""
    n, size = rows["t"].shape[0], limit // horizon + 2
    empty = lambda *shape: jax.tree.map(lambda x: jnp.zeros((*shape, *x.shape[1:]), x.dtype), rows)  # noqa: E731
    return dict(games=empty(size, n), length=jnp.zeros(n, jnp.int32), normal=jnp.ones(n, bool), first=jnp.ones((), bool),
                won=empty(size, WINS), won_length=jnp.zeros(WINS, jnp.int32), count=jnp.zeros((), jnp.int32))


def update(s, rows, done, term, r, horizon):
    """rows: compact states at the start of the window. done, term, r: what happened in it, (horizon, games)."""
    n = rows["t"].shape[0]
    col = jnp.arange(n)
    # A game that started along an old win has a late clock at once. Its own win would store only the end, so it does not count.
    normal = jnp.where(s["length"] == 0, s["first"] | (rows["t"] <= horizon), s["normal"])
    games = jax.tree.map(lambda g, x: g.at[s["length"], col].set(x), s["games"], rows)
    length = s["length"] + 1
    end = jnp.argmax(done, 0)
    ended = done.any(0)
    win = ended & term[end, col] & (r[end, col] > .5) & normal
    order = jnp.argsort(~win)[:PER_UPDATE]  # won games first
    new = win[order]
    slot = jnp.where(new, (s["count"] + jnp.cumsum(new) - 1) % WINS, WINS)  # WINS: outside, dropped
    won = jax.tree.map(lambda w, g: w.at[:, slot].set(g[:, order], mode="drop"), s["won"], games)
    return dict(games=games, length=jnp.where(ended, 0, length), normal=normal, first=jnp.zeros((), bool), won=won,
                won_length=s["won_length"].at[slot].set(length[order], mode="drop"), count=s["count"] + new.sum())


def pick(s, key, n):
    """(compact states drawn along the won games, which of n starting states they replace)"""
    k1, k2, k3 = jax.random.split(key, 3)
    game = jax.random.randint(k1, (n,), 0, jnp.clip(s["count"], 1, WINS))
    at = jnp.floor(jax.random.uniform(k2, (n,)) * s["won_length"][game]).astype(jnp.int32)
    return jax.tree.map(lambda w: w[at, game], s["won"]), jax.random.bernoulli(k3, .5, (n,)) & (s["count"] > 0)


class OwnWins:
    def __init__(self, env, horizon, state, out):
        self.state = init(env.compact(state), env.time_limit, horizon)
        self.file, self.calls = Path(out) / "own_wins.jsonl", 0

        def mix(s, pool, key):
            rows, use = pick(s, key, pool.index.shape[0])
            fresh = env.compact(pool)
            rows["aux"] = {**rows["aux"], "trial": fresh["aux"]["trial"]}  # new random pushes, not those of the old game
            old = env.restore(rows)
            return jax.tree.map(lambda a, b: jnp.where(use.reshape(-1, *[1] * (b.ndim - 1)), a, b), old, pool)
        self._mix = jax.jit(mix)
        self._update = jax.jit(lambda s, state, o: update(s, env.compact(state), o["done"], o["term"], o["r"], horizon), donate_argnums=0)

    def update(self, state, outs):
        self.state = self._update(self.state, state, {k: outs[k] for k in ("done", "term", "r")})
        self.calls += 1
        if self.calls % 20 == 0:
            with open(self.file, "a", encoding="utf-8") as f:
                f.write(json.dumps(dict(updates=self.calls, wins_from_the_normal_start=int(self.state["count"]))) + "\n")

    def mix(self, pool, key):
        return self._mix(self.state, pool, key)
