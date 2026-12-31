"""Can a setting that limits commands matter on a level? The hand-written winning run, with NablaPO's training noise. CPU, no training.

    PYTHONPATH=. .venv/bin/python -m reference.command_limits GAMES LEVEL...                                    PlayGrad's MuJoCo version
    PYTHONPATH=.:upstream/Kinetix .venv-kinetix/bin/python -m reference.command_limits --original GAMES LEVEL...   original Kinetix
    --caps 1,1.2,1.4   what a full command is sent as (default 1,3)      --noise .2   the training noise

`cap`: NablaPO's targets stop at 1, so noise can only weaken a full command. `off`: what a thruster that is off is sent as.
--still: no noise on commands of exactly 0, which switch a motor off. The least noise there makes it brake instead.
Game i gets the same noise under every cap. `power` is the average share of full power that reached the game when the run asked for full power.
"""
import argparse
from types import SimpleNamespace

import numpy as np

from solutions.run import Layout, controller


def poses(level):
    """The bodies' poses and speeds at the start, by body id."""
    q = np.array([[*b["position"], b["rotation"]] for b in level.bodies], float)
    return q, np.zeros_like(q)


class Games:
    """Every (cap, game) pair of one level. send() turns the run's commands into what the game receives."""

    still = False

    def __init__(self, name, games, caps, off=0, noise=.2):
        self.layout, self.code, self.off, self.noise = Layout(name), controller(name), off, noise
        self.p, self.caps = SimpleNamespace(**self.code.PARAMS), np.repeat(caps, games)
        self.rngs = [np.random.default_rng(i) for _ in caps for i in range(games)]
        self.memory, self.used = [{} for _ in self.rngs], np.asarray(self.layout.used) > 0
        self.asked, self.got = np.zeros(len(self.rngs)), np.zeros(len(self.rngs))

    def send(self, i, t, q, v):
        u = np.clip(np.asarray(self.code.act(t, q.copy(), v.copy(), self.layout, self.memory[i], self.p), float), [-1] * 4 + [0] * 2, 1) * self.used
        full = np.abs(u) > .999
        sent = np.where(full, self.caps[i] * np.sign(u), u)
        sent[4:] = np.where(u[4:] <= .001, self.off, sent[4:])
        noise = self.noise * self.rngs[i].normal(size=6)
        if self.still:
            noise = np.where(u == 0, 0, noise)
        sent = np.clip((sent + noise) * self.used, -1, 1)
        self.asked[i] += full.sum()
        self.got[i] += (sent * np.sign(u))[full].sum()
        return sent


def play_ours(name, games, caps, off=0, noise=.2):
    from playgrad.levels import Level
    g, level = Games(name, games, caps, off, noise), Level(name)
    slots, won = list(level.slots), np.zeros(len(g.rngs), bool)
    for i in range(len(won)):
        (q, v), s, t = poses(level), level.reset(), 0
        while not (s["terminated"] or s["truncated"]):
            q[slots], v[slots] = np.reshape(s["q"], (-1, 3)), np.reshape(s["v"], (-1, 3))
            s = level.step(s, g.send(i, t, q, v))
            t += 1
        won[i] = s["event"] == 1
    return won, g


def play_original(name, games, caps, off=0, noise=.2):
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType

    from reference.original import load_from_json_file
    start, fixed, params = load_from_json_file(name)
    env, g = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False), Games(name, games, caps, off, noise)

    @jax.jit
    @jax.vmap
    def play(s, a, live):
        _, t, _, done, info = env.step(jax.random.PRNGKey(0), s, a, params)
        return jax.tree.map(lambda x, y: jnp.where(live, x, y), t, s), done, info["GoalR"] & done

    n = len(g.rngs)
    state, live, won = jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), start), np.ones(n, bool), np.zeros(n, bool)
    both = lambda k: np.concatenate([np.asarray(getattr(state.polygon, k)), np.asarray(getattr(state.circle, k))], 1)  # noqa: E731
    for t in range(params.max_timesteps):
        q, v = (np.dstack([both(a), both(b)]).astype(float) for a, b in (("position", "rotation"), ("velocity", "angular_velocity")))
        actions = np.zeros((n, 6), np.float32)
        for i in np.flatnonzero(live):
            actions[i] = g.send(i, t, q[i], v[i])
        state, done, goal = play(state, actions, live)
        won |= live & np.asarray(done) & np.asarray(goal)
        live &= ~np.asarray(done)
        if not live.any():
            break
    return won, g


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("games", type=int)
    a.add_argument("levels", nargs="+")
    a.add_argument("--caps", default="1,3")
    a.add_argument("--noise", type=float, default=.2)
    a.add_argument("--still", action="store_true")
    a.add_argument("--original", action="store_true")
    a = a.parse_args()
    Games.still = a.still
    caps = [float(x) for x in a.caps.split(",")]
    for name in a.levels:
        for off in (0, -1) if Layout(name).thrusters else (0,):
            won, g = (play_original if a.original else play_ours)(name, a.games, caps, off, a.noise)
            won, asked, got = (x.reshape(len(caps), -1) for x in (won, g.asked, g.got))
            for cap, w, x, y in zip(caps, won, asked, got):
                print(f"{'original' if a.original else 'ours':8} {name:26} off {off:2} noise {a.noise:g} cap {cap:<4g} wins {w.sum():3} of {a.games} (first 24: {w[:24].sum():2})"
                      f"  power {y.sum() / max(x.sum(), 1):.3f}", flush=True)
