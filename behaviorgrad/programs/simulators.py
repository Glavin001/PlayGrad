"""Programs in which every step is one block without a simple formula (item 2c of docs/roadmap.md). The block stands for a simulator from outside: we get its result and its gradient, no finer steps.

    balls     N balls between two walls. Each hangs on a spring, is pushed, slowed down by the air, and bounces off its neighbours and the walls. 3 N numbers go in, 2 N come out
    tanks     N water tanks in a row. Each gets water and runs out through a hole, partly into the next one. When it is full it spills over into the next one. 2 N numbers go in, N come out

Simulator(kind, N, seed) draws masses, springs, holes and so on from the seed. Nobody tells them to a student.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np

import behaviorgrad as bg

SMALL = 10            # small time steps inside of one block
GAP, WALL = .6, .8    # balls closer than this touch. The walls stand this far from the resting places of the first and the last ball
STIFF, DAMP = 80., 20. # of the springs between two balls that touch
START = 1.            # how far from rest a run may start


class Simulator:
    def __init__(self, kind, N, seed):
        self.kind, self.N, rng = kind, N, np.random.default_rng([seed, N, KINDS.index(kind)])
        if kind != "tanks":
            self.mass, self.spring, self.air, self.bounce, self.push = (rng.uniform(a, b, N).astype(np.float32) for a, b in ((.7, 1.5), (1.5, 3), (.4, .8), (.5, .8), (2, 4)))
            self.states, self.inputs = 2 * N, 3 * N
        else:
            self.hole, self.wide, self.flow, self.on = (rng.uniform(a, b, N).astype(np.float32) for a, b in ((1, 1.6), (.8, 1.4), (.8, 1.5), (.3, .6)))
            self.states, self.inputs = N, 2 * N
        self.move = bg.outside(functools.partial(self.block))
        self.move.__name__ = kind

    def block(self, z):
        """One step: numbers in, numbers out. z: the state, then what is done to it"""
        return self.look(z)[0]

    def look(self, z):
        """(the next state, how many times something hit or spilled on the way)"""
        return dict(balls=self._balls, springs=self._springs, tanks=self._tanks)[self.kind](z)

    def _balls(self, z):
        N, dt, hits = self.N, .4 / SMALL, 0
        x, v, push = z[:N], z[N:2 * N], z[2 * N:] * self.push  # x: distance from the resting place. The resting places are 1 apart
        def small(now, _):
            x, v, hits = now
            v = v + dt * (push - self.spring * x - self.air * v * (1 + jnp.abs(v))) / self.mass
            x = x + dt * v
            for side, i in ((-1, 0), (1, N - 1)):
                hit = side * x[i] > WALL - GAP / 2
                hits += hit
                x, v = x.at[i].set(jnp.where(hit, side * (WALL - GAP / 2), x[i])), v.at[i].set(jnp.where(hit & (side * v[i] > 0), -self.bounce[i] * v[i], v[i]))
            for i in range(N - 1):
                near = GAP - (1 + x[i + 1] - x[i])
                hit, closing, a, b = near > 0, v[i] - v[i + 1], self.mass[i], self.mass[i + 1]
                hits += hit
                kick = jnp.where(hit & (closing > 0), (1 + self.bounce[i]) * closing * a * b / (a + b), 0.)
                x = x.at[i].add(jnp.where(hit, -near / 2, 0.)).at[i + 1].add(jnp.where(hit, near / 2, 0.))
                v = v.at[i].add(-kick / a).at[i + 1].add(kick / b)
            return (x, v, hits), None
        x, v, hits = jax.lax.scan(small, (x, v, hits), None, SMALL)[0]
        return jnp.concatenate([x, v]), hits

    def _springs(self, z):
        N, dt = self.N, .4 / SMALL
        push, at = z[2 * N:] * self.push, jnp.arange(N)

        def small(now, _):
            x, v, hits = now
            place = jnp.concatenate([jnp.array([-WALL - GAP / 2]), at + x, jnp.array([N - 1 + WALL + GAP / 2])])  # a wall is like a ball that does not move
            speed = jnp.concatenate([jnp.zeros(1), v, jnp.zeros(1)])
            deep = jnp.maximum(GAP - (place[1:] - place[:-1]), 0)
            force = deep * (STIFF + DAMP * (speed[:-1] - speed[1:]))
            v = v + dt * (push - self.spring * x - self.air * v * (1 + jnp.abs(v)) + force[:-1] - force[1:]) / self.mass
            return (x + dt * v, v, hits + (deep > 0).sum()), None
        x, v, hits = jax.lax.scan(small, (z[:N], z[N:2 * N], 0), None, SMALL)[0]
        return jnp.concatenate([x, v]), hits

    def _tanks(self, z):
        N, dt, hits = self.N, 1.5 / SMALL, 0
        h, water = z[:N], (z[N:] + 1) / 2 * self.flow
        def small(now, _):
            h, hits = now
            out = self.hole * (jnp.sqrt(jnp.maximum(h, 0) + .01) - .1)
            h = h + dt * (water + jnp.concatenate([jnp.zeros(1), (self.on * out)[:-1]]) - out) / self.wide
            for i in range(N):  # what is above the rim runs into the next tank
                over = jnp.maximum(h[i] - 1, 0)
                hits += over > 0
                h = h.at[i].add(-over)
                if i < N - 1:
                    h = h.at[i + 1].add(over * self.wide[i] / self.wide[i + 1])
            return (h, hits), None
        h, hits = jax.lax.scan(small, (h, hits), None, SMALL)[0]
        return h, hits

    # as a program

    def program(self, n):
        """n steps. In the rows of inputs the start comes first, then what is done in step 0, 1, ..."""
        move, N, states = self.move, self.inputs - self.states, self.states
        low = 0 if self.kind == "tanks" else -1

        @bg.rule
        def simulate(start: bg.Many(bg.Real(low, 1), states), push: bg.Many(bg.Real(-1, 1), over=[(t, i) for t in range(n) for i in range(N)])):
            state = start  # a list
            for t in range(n):
                state = move(*state, *[push[t, i] for i in range(N)])
            return state[0]
        return simulate

    def draw(self, rng, n, runs):
        start = rng.uniform(0 if self.kind == "tanks" else -1, 1, (runs, self.states))
        if self.kind != "tanks":  # inside of the walls and not into each other
            start[:, :self.N] *= (1 - GAP) / 2
            start[:, self.N:] *= 2 * START
        return np.concatenate([start, rng.uniform(-1, 1, (runs, n * (self.inputs - self.states)))], 1).astype(np.float32)

    @functools.cached_property
    def _path(self):
        @functools.partial(jax.jit, static_argnums=2)
        def path(start, push, n):
            def one(state, now):
                new, hits = self.look(jnp.concatenate([state, now]))
                return new, (new, hits)
            return jax.vmap(lambda s, p: jax.lax.scan(one, s, p)[1])(start, push)
        return path

    def path(self, x):
        """[run, step, state] and [run, step] how many hits, for rows of inputs, without the rule"""
        n = (x.shape[1] - self.states) // (self.inputs - self.states)
        start, push = x[:, :self.states], x[:, self.states:].reshape(len(x), n, -1)
        states, hits = self._path(jnp.asarray(start), jnp.asarray(push), n)
        return np.asarray(states), np.asarray(hits)


KINDS = ["springs", "tanks", "balls"]
