"""Does NablaEngine move like MuJoCo and like original Kinetix, and are its slopes right? No training.

  python -m reference.engine_probe play OUT_DIR LEVEL            NablaEngine, needs the learner environment and a GPU
  python -m reference.engine_probe original OUT_DIR LEVEL...     the same decisions in original Kinetix (.venv-kinetix, CPU)
  python -m reference.engine_probe compare OUT_DIR LEVEL...      the same decisions and slopes in MuJoCo, and the table (.venv, CPU)

play: random commands from the normal start. Every state, command and next state is saved, so the others start from exactly the same states.
Slopes: from 128 of these states, how the score and the speeds (one random mix) after 1 and after 8 decisions change when one command is raised for the whole window.
  engine slope       NablaEngine's own derivative, the one NablaPO follows
  engine difference  (score at command + e) - (score at command - e), over 2 e, in NablaEngine, for e = .01 and .003
  MuJoCo difference  the same in MuJoCo, double precision, e = .001
Commands stay away from their limits. A case counts only if the differences agree with each other. Else the motion has a jump there, and no slope is right.
"""
from pathlib import Path
import sys

import numpy as np

ROWS, DECISIONS, HOLD, CASES, WINDOW, SIZES = 64, 48, 8, 128, 8, (.01, .003)
GOALS = ("score, 1 decision", "speeds, 1 decision", "score, 8 decisions", "speeds, 8 decisions")


def commands():
    a = np.repeat(np.random.default_rng(0).uniform(.05, .95, (DECISIONS // HOLD, ROWS, 6)), HOLD, 0)
    a[..., :4] = 2 * a[..., :4] - 1
    return a.astype(np.float32)


def mix(n):
    return np.random.default_rng(1).normal(size=n).astype(np.float32)


def play(out, name, engine=None):
    import jax
    import jax.numpy as jnp
    if engine is None:
        from playgrad.engine import Engine
        from playgrad.levels import Level
        import tempfile

        def missing(*args, **kwargs):
            raise RuntimeError("engine code not in the cache")  # a compilation takes minutes, and would leave the GPU idle
        level, make = Level(name), tempfile.mkdtemp
        tempfile.mkdtemp = missing
        engine = Engine(level.model, level.scene, level.reset())
        tempfile.mkdtemp = make
    ended = lambda s: (s.event != 0) | (s.step >= engine.level.params["max_timesteps"])  # noqa: E731
    hold = lambda stop, old, new: jax.tree.map(lambda x, y: jnp.where(stop.reshape(-1, *[1] * (x.ndim - 1)), x, y), old, new)  # noqa: E731
    keep = lambda s: dict(q=s.q, v=s.v, warm=s.warm, distance=s.distance, step=s.step, event=s.event, score=s.score, ended=ended(s))  # noqa: E731

    def body(s, a):
        t = hold(ended(s), s, engine.step(s, a))
        return t, (keep(s), keep(t))
    a = commands()
    before, after = jax.device_get(jax.jit(lambda s: jax.lax.scan(body, s, a)[1])(engine.reset(ROWS)))
    picks = np.argwhere(~before["ended"][:DECISIONS - WINDOW])
    picks = picks[np.random.default_rng(2).permutation(len(picks))[:CASES]]
    picks = np.concatenate([picks, np.repeat(picks[:1], CASES - len(picks), 0)])
    first = engine.reset(CASES)
    first = first._replace(**{k: jnp.asarray(before[k][picks[:, 0], picks[:, 1]]) for k in first._fields if k in before})
    window = jnp.asarray(np.stack([a[picks[:, 0] + h, picks[:, 1]] for h in range(WINDOW)]))
    m = mix(before["v"].shape[-1])

    def results(shift, first, window):  # shift: (case, 6) -> (goal, case), and which events happened
        def body(s, a):
            t = hold(ended(s), s, engine.step(s, a + shift))
            return t, (t.score - first.score, t.v @ m, t.event)
        score, speed, event = jax.lax.scan(body, first, window)[1]
        return jnp.stack([score[0], speed[0], score[-1], speed[-1]]), jnp.stack([event[0], event[0], event[-1], event[-1]])
    zero = jnp.zeros((CASES, 6))
    slope = jax.jit(lambda i: jax.grad(lambda x: results(x, first, window)[0][i].sum())(zero))
    slopes = np.stack([np.asarray(slope(i)) for i in range(4)])
    shifts = np.array([[sign * e * np.eye(6)[c] for sign in (0, 1, -1)] for e in SIZES for c in range(6)], np.float32).reshape(-1, 6)
    k = len(shifts)
    many = lambda x, axis: jnp.repeat(x, k, axis)  # noqa: E731
    value, event = jax.jit(results)(jnp.tile(shifts, (CASES, 1)), jax.tree.map(lambda x: many(x, 0), first), many(window, 1))
    fold = lambda x: np.asarray(x).reshape(4, CASES, len(SIZES), 6, 3)  # noqa: E731
    Path(out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(Path(out) / f"{name.replace('/', '-')}.npz", a=a, picks=picks, slopes=slopes, values=fold(value), events=fold(event),
                        **{f"before_{k}": v for k, v in before.items()}, **{f"after_{k}": v for k, v in after.items()})
    print(name, "saved", flush=True)


def original(out, names):
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from reference.level_facts import place, pose
    from reference.original import load_from_json_file
    made = {}
    for name in names:
        file = Path(out) / f"{name.replace('/', '-')}.npz"
        z, (start, fixed, params) = np.load(file), load_from_json_file(name)
        moving = np.concatenate([np.asarray(b.active & (b.inverse_mass > 0)) for b in (start.polygon, start.circle)])
        still = np.asarray(pose(start))

        def full(x, base):
            y = np.broadcast_to(base, (*x.shape[:-1], *base.shape)).copy()
            y[..., moving, :] = x.reshape(*x.shape[:-1], -1, 3)
            return jnp.float32(y.reshape(-1, *base.shape))
        if name[0] not in made:
            env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)

            def one(start, params, q, v, a, distance, step):
                s = place(start, q, v).replace(last_distance=distance, timestep=step)
                _, s, r, done, info = env.step(jax.random.PRNGKey(0), s, a, params)
                return pose(s), pose(s, ("velocity", "angular_velocity")), r, done, info["GoalR"]
            made[name[0]] = jax.jit(jax.vmap(one, (None, None, 0, 0, 0, 0, 0)))
        flat = lambda k: z[k].reshape(-1)  # noqa: E731
        q, v, r, done, goal = map(np.asarray, made[name[0]](start, params, full(z["before_q"], still), full(z["before_v"], 0 * still), jnp.asarray(z["a"].reshape(-1, 6)),
                                                            jnp.asarray(flat("before_distance")), jnp.asarray(flat("before_step"))))
        shape = z["before_q"].shape
        np.savez_compressed(file.with_suffix(".original.npz"), q=q[:, moving].reshape(shape), v=v[:, moving].reshape(shape),
                            event=np.where(goal & done, 1, np.where(done & (r < -.5), -1, 0)).reshape(shape[:2]))
        print(name, "original done", flush=True)


def mujoco(out, name):
    """MuJoCo's next states and differences for the same cases."""
    from playgrad.levels import Level
    z, level = np.load(Path(out) / f"{name.replace('/', '-')}.npz"), Level(name)
    base, m, e = level.reset(), mix(level.model.nv).astype(float), .001

    def state(t, i):
        return base | dict(q=z["before_q"][t, i].astype(float).tolist(), v=z["before_v"][t, i].astype(float).tolist(), distance=float(z["before_distance"][t, i]),
                           step=int(z["before_step"][t, i]), score=0.)
    live = np.argwhere(~z["before_ended"])
    live = live[np.random.default_rng(3).permutation(len(live))[:400]]
    after = [level.step(state(t, i), z["a"][t, i]) for t, i in live]
    values, events = np.zeros((4, CASES, 6, 3)), np.zeros((4, CASES, 6, 3), int)
    for case, (t, i) in enumerate(z["picks"]):
        for c in range(6):
            for k, sign in enumerate((0, 1, -1)):
                if k == 0 and c:
                    values[:, case, c, 0], events[:, case, c, 0] = values[:, case, 0, 0], events[:, case, 0, 0]
                    continue
                s = state(t, i)
                for h in range(WINDOW):
                    if not (s["terminated"] or s["truncated"]):
                        a = z["a"][t + h, i].astype(float)
                        a[c] += sign * e
                        s = level.step(s, a)
                    if h in (0, WINDOW - 1):
                        g = 0 if h == 0 else 2
                        values[g:g + 2, case, c, k], events[g:g + 2, case, c, k] = (s["score"], np.dot(s["v"], m)), s["event"]
    return live, after, values, events, e


def compare(out, name):
    z = np.load(Path(out) / f"{name.replace('/', '-')}.npz")
    live, after, values, events, e = mujoco(out, name)
    pick = lambda x: x[live[:, 0], live[:, 1]]  # noqa: E731
    speeds = lambda x: np.reshape(x, (len(live), -1, 3))[..., :2]  # noqa: E731
    row, engine = {}, speeds(pick(z["after_v"]))
    far = lambda x, y: np.abs(x - y).max((1, 2))  # noqa: E731
    ours = speeds([s["v"] for s in after])
    row["engine - MuJoCo"] = [float(x) for x in np.quantile(far(engine, ours), (.5, .9, 1))]
    row["events, engine other than MuJoCo"] = int((pick(z["after_event"]) != [s["event"] for s in after]).sum())
    file = Path(out) / f"{name.replace('/', '-')}.original.npz"
    if file.exists():
        o = np.load(file)
        row["engine - original"] = [float(x) for x in np.quantile(far(engine, speeds(pick(o["v"]))), (.5, .9, 1))]
        row["MuJoCo - original"] = [float(x) for x in np.quantile(far(ours, speeds(pick(o["v"]))), (.5, .9, 1))]
        row["events, engine other than original"] = int((pick(z["after_event"]) != pick(o["event"])).sum())
    used = np.array([any(j["motor_on"] and not j["is_fixed_joint"] and j["motor_binding"] == c for j in level_of(name).joints) if c < 4 else
                     any(t["thruster_binding"] == c - 4 for t in level_of(name).thrusters) for c in range(6)])
    near = lambda x, y, scale: np.abs(x - y) <= .002 * scale + .1 * np.maximum(np.abs(x), np.abs(y))  # noqa: E731
    for g, goal in enumerate(GOALS):
        v = z["values"][g].astype(float)  # (case, size, channel, 0 / + / -)
        d = (v[..., 1] - v[..., 2]) / (2 * np.array(SIZES)[:, None])
        same = (z["events"][g] == z["events"][g][..., :1]).all((1, 3))
        m = (values[g][..., 1] - values[g][..., 2]) / (2 * e)
        s, scale = z["slopes"][g], max(np.median(np.abs(m[:, used])), 1e-6)  # the average is ruled by a few huge ones
        ok = same & (events[g] == events[g][..., :1]).all(-1) & near(d[:, 0], d[:, 1], scale) & used
        both = ok & near(d[:, 1], m, scale)
        row[goal] = dict(cases=int(used.sum() * CASES), smooth=int(ok.sum()), slope_ok=int((ok & near(s, d[:, 1], scale)).sum()),
                         smooth_in_both=int(both.sum()), slope_ok_in_both=int((both & near(s, m, scale)).sum()),
                         typical=float(np.median(np.abs(m[:, used]))), typical_slope=float(np.median(np.abs(s[:, used]))), largest_slope=float(np.abs(s).max()),
                         unused_slope=float(np.abs(s[:, ~used]).max()) if (~used).any() else 0., not_finite=int((~np.isfinite(s)).sum()),
                         correlation=float(np.corrcoef(s[both], m[both])[0, 1]) if both.sum() > 2 else None)
    return row


def level_of(name, made={}):  # noqa: B006
    from playgrad.levels import Level
    if name not in made:
        made[name] = Level(name)
    return made[name]


def main(what, out, *names):
    if what == "play":
        play(out, *names)
    elif what == "original":
        original(out, names)
    else:
        import json
        from multiprocessing import Pool
        with Pool(4) as pool:
            rows = dict(zip(names, pool.starmap(compare, [(out, n) for n in names], chunksize=1)))
        (Path(out) / "table.json").write_text(json.dumps(rows, indent=1))
        for name, row in rows.items():
            print(name)
            for k, v in row.items():
                print("   ", k, v)


if __name__ == "__main__":
    main(*sys.argv[1:])
