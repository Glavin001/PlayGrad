"""One decision at a time: from the same state and with the same command, do original Kinetix and PlayGrad's version of a level do the same?

  python -m reference.level_steps play OUT.npz LEVEL...       original Kinetix, 8 games of 48 decisions with random commands (.venv-kinetix, CPU)
  python -m reference.level_steps compare OUT.npz             the same states and commands in PlayGrad's level on CPU MuJoCo (.venv)

Rules must agree: what the policy sees, how a decision ends (goal, hazard, neither), and what it pays. Speeds agree only roughly, because contacts and joints are soft
in MuJoCo and in NablaEngine. Kinetix's strong motors also make light wheels jump between two speeds every half-step, in both games, and a small difference in a contact can
swap the two, so the spin of a wheel can differ a lot after one decision while the car moves the same.
"""
import sys
from zlib import crc32

import numpy as np

GAMES, DECISIONS, HOLD, CHECKED = 8, 48, 8, 60


def play(out, *names):
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from reference.level_facts import pose
    from reference.original import load_from_json_file
    made, rows = {}, {}
    look = lambda s: dict(q=pose(s), v=pose(s, ("velocity", "angular_velocity")))  # noqa: E731
    for name in names:
        level, fixed, params = load_from_json_file(name)
        if name[0] not in made:
            env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)

            def run(level, params, commands):
                def body(c, a):
                    s, obs, live = c
                    o, t, r, done, info = env.step(jax.random.PRNGKey(0), s, a, params)
                    event = jnp.where(info["GoalR"] & done, 1, jnp.where(done & (r < -.5), -1, 0))
                    return (t, o, live & ~done), dict(look(s), obs=obs, distance=s.last_distance, step=s.timestep, a=a, live=live, event=event, r=r, q2=look(t)["q"], v2=look(t)["v"])
                return jax.lax.scan(body, (level, env.get_obs(level), True), commands)[1]
            made[name[0]] = jax.jit(jax.vmap(run, (None, None, 0)))
        a = np.repeat(np.random.default_rng(crc32(name.encode())).uniform(-1.5, 1.5, (GAMES, DECISIONS // HOLD, 6)), HOLD, 1)  # beyond the limits too
        a[0], a[1], a[2, :, :4], a[2, :, 4:] = 0, 1, -1, 0
        rows |= {f"{name}|{k}": np.asarray(x) for k, x in made[name[0]](level, params, jnp.float32(a)).items()}
    np.savez_compressed(out, **rows)


def compare(file):
    """{level: largest difference in what the policy sees, decisions with another ending / with an ending in the original, largest difference in pay, median difference in speed,
    how far a goal or hazard is from its place in the original after 48 decisions without any command}

    Pay is compared exactly: our rule on the original's own positions, for decisions that do not end the game."""
    import jax
    import jax.numpy as jnp
    from playgrad.levels import Level
    from playgrad.observations import initial_contacts, make_observer
    rows = {}
    with np.load(file) as z:
        for name in dict.fromkeys(k.split("|")[0] for k in z.files):
            level, live = Level(name), z[f"{name}|live"]
            d = {k: z[f"{name}|{k}"][live] for k in ("q", "v", "obs", "distance", "step", "a", "event", "r", "q2", "v2")}
            q, v, v2 = (d[k][:, list(level.slots)] for k in ("q", "v", "v2"))
            flat = lambda x: jnp.float32(x.reshape(len(x), -1))  # noqa: E731
            seen = jax.jit(jax.vmap(make_observer(level, "symbolic_flat"), (0, 0, None)))(flat(q), flat(v), jnp.asarray(initial_contacts(level)))
            before, after = d["distance"].astype(float), level.distance(d["q2"][:, list(level.slots)].reshape(len(q), -1).astype(float))
            going = (d["event"] == 0) & (d["step"] + 1 < level.params["max_timesteps"])
            pay = np.abs(level.outcome(d["step"] + 1, d["event"], before, after)[2] - d["r"])[going]
            other, speed, start = 0, [0.], level.reset()
            last, rest = np.flatnonzero(d["event"]), np.random.default_rng(0).permutation(np.flatnonzero(d["event"] == 0))
            for i in np.r_[last, rest][:CHECKED]:  # every decision that ends a game, and others
                x = level.step(start | dict(q=q[i].ravel().tolist(), v=v[i].ravel().tolist(), distance=float(d["distance"][i])), d["a"][i])
                other += x["event"] != d["event"][i]
                if len(level.slots):
                    speed.append(np.abs(np.reshape(x["v"], (-1, 3)) - v2[i])[:, :2].max())
            idle, x, q0 = 0., start, z[f"{name}|q"][0][:, list(level.slots)]  # game 0 has no commands
            for _ in range(int(z[f"{name}|live"][0].sum()) - 1):
                x = level.step(x, [0.] * 6) if not x["terminated"] else x
            special = [k for i, k in level.slots.items() if next(b["role"] for b in level.active if b["id"] == i) in (2, 3)]
            if special and not x["terminated"]:
                idle = np.linalg.norm((np.reshape(x["q"], (-1, 3)) - q0[int(z[f"{name}|live"][0].sum()) - 1])[special, :2], axis=1).max()
            rows[name] = [float(np.abs(np.asarray(seen) - d["obs"]).max()), f"{other}/{len(last)}", float(pay.max(initial=0)), float(np.median(speed)), float(idle)]
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "play":
        play(*sys.argv[2:])
    else:
        for name, row in compare(sys.argv[2]).items():
            print(f"{name:32} seen {row[0]:.1e}   other endings {row[1]}   pay {row[2]:.1e}   speed {row[3]:.3f}   drift {row[4]:.3f}")
