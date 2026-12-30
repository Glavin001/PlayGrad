"""A function from outside as one step of a rule: a simulator, a library, another language. We get its results and its gradient, but cannot look into it.

    move = bg.outside(simulator)                                        a JAX function: an array goes in, an array comes out
    move = bg.outside(engine, gradient=engine_slopes, gives=4)          any other function. gradient(array) returns [number that comes out, number that goes in]

    @bg.rule
    def path(push: bg.Many(bg.Real(-1, 1), over=range(5))):
        state = [0., 0., 0., 0.]
        for t in range(5):
            state = move(state, push[t])
        return state[0]

Every number that comes out is a formula with a line of its own. The student learns it like any other formula: from what it gives, and from its slope for every number that goes in.
The slopes are taken from the function as it says them. Where it jumps, as in a collision, they are those of the side that was taken, and say nothing about the jump.
Without a gradient a function can only be wrapped with bg.opaque.
"""
import functools

from .number import TAPE, Num, lift


def _flat(values): return [n for v in values for n in (_flat(v) if isinstance(v, (list, tuple)) else [v])]


class outside:
    """See above. gives: how many numbers come out. It has to be said for a function that is not made of JAX"""
    def __init__(self, f, gradient=None, gives=None):
        if gradient is not None and gives is None:
            raise TypeError(f"bg.outside: say how many numbers {f.__name__} returns, for example gives=4")
        self.f, self.gradient, self.gives = f, gradient, gives
        functools.update_wrapper(self, f)

    @functools.cached_property
    def run(self):
        """The function for JAX"""
        import jax
        import jax.numpy as jnp
        import numpy as np
        if self.gradient is None:
            return lambda x: jnp.atleast_1d(self.f(x))

        def ask(f, shape, x):
            def call(x): return np.asarray(f(np.asarray(x, np.float64)), np.float32).reshape(shape)
            return jax.pure_callback(call, jax.ShapeDtypeStruct(shape, jnp.float32), x, vmap_method="sequential")

        @jax.custom_jvp
        def run(x): return ask(self.f, (self.gives,), x)

        @run.defjvp
        def _(x, d): return run(x[0]), ask(self.gradient, (self.gives, x[0].shape[0]), x[0]) @ d[0]
        return run

    def __call__(self, *values):
        import jax
        import jax.numpy as jnp
        numbers, tape = [lift(v) for v in _flat(values)], TAPE.get()
        x = jnp.stack([jnp.float32(n.v) for n in numbers])
        if any(not (isinstance(n.d, int) and n.d == 0) for n in numbers) and tape is not None:  # a what-if: which way does the result move?
            y, d = jax.jvp(self.run, (x,), (jnp.stack([jnp.float32(n.d) for n in numbers]),))
        else:
            y, d = self.run(x), None
        if tape is None:
            return self._out([float(v) for v in y])
        out = [Num(v, 0 if d is None else d[i], None, False, (f"{self.__name__}[{i}]", *(n.tree for n in numbers))) for i, v in enumerate(y)]
        if tape.record is not None:
            from .record import site
            file, line, exact = site()
            out = [tape.record.step("formula", [((), n)], n, spot=(file, line, f"{exact}.{i}")) for i, n in enumerate(out)]
            for s in tape.record.steps[-len(out):]:
                s.outside = True
        return self._out(out)

    def _out(self, numbers): return numbers if len(numbers) > 1 else numbers[0]
