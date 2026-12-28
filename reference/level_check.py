"""Can each Kinetix level be won, and does NablaEngine's version of it behave like the original? No training.

python -m reference.level_check kinetix|nabla OUT_DIR LEVEL... [--particles N] [--tries N] [--seconds S] [--no-panel]
Panel: the 100 fixed command scripts of scripts/kinetix_matrix_policy.py, the same in both simulators. Outcomes, lengths and paths are saved.
Search: each particle is a full game state. Every few decisions, particles that hit a hazard are dropped and the others are resampled so that
different positions stay represented, with some preference for states near the goal. The parent links give the commands of a winner.
A level counts as won only when those commands, played from the authored start, end in the game's own goal event.
The search uses saved simulator states, so it shows that a win exists. It says nothing about how hard the level is to learn.
`nabla` needs the learner environment and a GPU.
"""
import argparse
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

LIMIT = 256


def pick(mask, a, b):
    return jax.tree.map(lambda x, y: jnp.where(mask.reshape(-1, *[1] * (x.ndim - 1)), x, y), a, b)


class Original:
    """Jax2D. One compilation serves every level of a size."""

    def __init__(self, normal_density=False, files=None):
        self.envs, self.normal_density, self.files = {}, normal_density, files

    def level(self, name):
        from kinetix.environment.env import make_kinetix_env
        from kinetix.environment.spaces import ActionType, ObservationType
        from kinetix.util.saving import load_from_json_file
        if self.files:
            path = (self.files / f"{name}.json").resolve()
            state, fixed, params = load_from_json_file(str(path))
            g = json.loads(path.read_text())["env_state"]["gravity"]  # Kinetix's loader ignores it and always uses 9.81
            state = state.replace(gravity=jnp.array([g["0"], g["1"]]))
        else:
            state, fixed, params = load_from_json_file(name)
        assert params.max_timesteps == LIMIT
        if self.normal_density:  # not the authored level. Shows what the saved density does
            def normal(body, density):
                return body.replace(inverse_mass=body.inverse_mass * density, inverse_inertia=body.inverse_inertia * density)
            state = state.replace(polygon=normal(state.polygon, state.polygon_densities), circle=normal(state.circle, state.circle_densities))
        if name[0] not in self.envs:
            self.envs[name[0]] = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)
        used = np.zeros(6, bool)  # four motor and two thruster bindings
        motor = np.asarray(state.joint.active & state.joint.motor_on & ~state.joint.is_fixed_joint)
        used[np.asarray(state.motor_bindings)[motor]] = True
        used[4 + np.asarray(state.thruster_bindings)[np.asarray(state.thruster.active)]] = True
        return name[0], (state, params), used

    def start(self, data, n):
        return jax.tree.map(lambda x: jnp.broadcast_to(x, (n, *jnp.shape(x))), data[0])

    def stepper(self, group):
        env = self.envs[group]

        def one(s, a, params):
            _, s, _, done, info = env.step(jax.random.PRNGKey(0), s, a, params)
            return s, done, info["GoalR"] & done
        return lambda s, a, data: jax.vmap(one, (0, 0, None))(s, a, data[1])

    def look(self, s, data):
        """positions, angles, velocities, which move, which are green, distance to the goal"""
        both = lambda f: jnp.concatenate([f(s.polygon), f(s.circle)], 1)  # noqa: E731
        moving = both(lambda b: b.active & (b.inverse_mass > 0))
        green = jnp.concatenate([s.polygon_shape_roles, s.circle_shape_roles], 1) == 1
        return both(lambda b: b.position), both(lambda b: b.rotation), both(lambda b: b.velocity), moving, green, s.last_distance


class Nabla:
    def __init__(self, cached_only=False):
        self.cached_only = cached_only

    def level(self, name):
        import mujoco  # noqa: F401
        from playgrad.engine import Engine
        from playgrad.levels import Level
        from playgrad.official_bridge import OfficialControl
        level = Level(name)
        if self.cached_only:  # a compilation takes minutes, and would leave the GPU idle
            import tempfile

            def missing(*args, **kwargs):
                raise RuntimeError("not compiled yet")
            keep, tempfile.mkdtemp = tempfile.mkdtemp, missing
        self.bridge = OfficialControl(Engine(level.model, level.scene, level.reset()), live_state=False)
        if self.cached_only:
            tempfile.mkdtemp = keep
        used = np.zeros(6, bool)
        for j in level.joints:
            if j["motor_on"] and not j["is_fixed_joint"]:
                used[j["motor_binding"]] = True
        for t in level.thrusters:
            used[4 + t["thruster_binding"]] = True
        self.green = jnp.array([b["role"] == 1 for b in level.moving])
        return name, (), used

    def start(self, data, n):
        return self.bridge.batch_reset(jax.random.PRNGKey(0), n)

    def stepper(self, group):
        def step(s, a, data):
            s = self.bridge.batch_step(s, a)
            return s, self.bridge.terminated(s) | self.bridge.truncated(s), (s.scene.event > 0) & ~s.invalid
        return step

    def look(self, s, data):
        q, v = (x.reshape(len(x), -1, 3) for x in (s.scene.q, s.scene.v))
        yes = jnp.ones(q.shape[:2], bool)
        return q[..., :2], q[..., 2], v[..., :2], yes, yes & self.green, s.scene.distance


def programs(sim, group, n, hold, climb=False):
    step = sim.stepper(group)

    def play(state, action, data):
        def body(c, _):
            s, live, goal = c
            t, done, won = step(s, action, data)
            return (pick(live, t, s), live & ~done, goal | (live & won)), None
        return jax.lax.scan(body, (state, jnp.ones(n, bool), jnp.zeros(n, bool)), None, hold)[0]

    def weights(s, live, key, data):
        xy, turn, speed, moving, green, distance = sim.look(s, data)

        def cells(x, mask):  # one weight per occupied cell, shared by its particles
            q = jnp.floor(x + jax.random.uniform(jax.random.fold_in(key, x.shape[-1]), x.shape[1:])) * mask[..., None]
            mix = jax.random.randint(jax.random.PRNGKey(7), x.shape[1:], 1, 2**30) | 1
            h = (q.astype(jnp.int32) * mix).sum((1, 2)).astype(jnp.uint32) >> 14
            count = jax.ops.segment_sum(live.astype(jnp.float32), h, 2**18)
            w = jnp.where(live, 1 / jnp.maximum(count[h], 1), 0.)
            return w / jnp.maximum(w.sum(), 1e-9)
        a = cells(jnp.concatenate([xy / .2, speed / 1.5], -1), green & moving)
        b = cells(jnp.concatenate([xy / .5, turn[..., None]], -1), moving)
        if climb:  # height counts, not the distance to the goal
            distance = -(xy[..., 1] * moving).sum(1) / moving.sum(1)
        rank = jnp.argsort(jnp.argsort(jnp.where(live & jnp.isfinite(distance), distance, jnp.inf)))
        c = jnp.where(live, jnp.exp(-rank / (n / 20)), 0.)
        return .4 * a + .35 * b + .25 * c / jnp.maximum(c.sum(), 1e-9)

    @jax.jit
    def search(start, data, used, key):
        def body(c, key):
            state, action, live = c
            k = jax.random.split(key, 6)
            parent = jax.random.choice(k[1], n, (n,), p=jnp.where(live.any(), weights(state, live, k[0], data), 1 / n))
            state, action = jax.tree.map(lambda x: x[parent], (state, action))
            bang = jax.random.randint(k[2], (n, 6), -1, 2).astype(jnp.float32)
            fresh = jnp.where(jax.random.bernoulli(k[3], .7, (n, 6)), bang, jax.random.uniform(k[4], (n, 6), minval=-1.))
            action = jnp.where(jax.random.bernoulli(k[5], .4, (n, 6)), fresh, action) * used
            state, alive, goal = play(state, action, data)
            distance = sim.look(state, data)[-1]
            alive &= live[parent] & jnp.isfinite(distance)
            return (state, action, alive), (parent, action, goal & live[parent], alive.sum(), jnp.where(alive, distance, jnp.inf).min())
        return jax.lax.scan(body, (start, jnp.zeros((n, 6)), jnp.ones(n, bool)), jax.random.split(key, LIMIT // hold))[1]

    @jax.jit
    def replay(start, data, commands):  # commands: (row, step, 6). Finished rows stay where they ended
        def body(c, a):
            s, live = c
            t, done, won = step(s, a, data)
            s = pick(live, t, s)
            xy = sim.look(s, data)[0]
            return (s, live & ~done), (live & done, live & won, xy)
        return jax.lax.scan(body, (start, jnp.ones(n, bool)), commands.swapaxes(0, 1))[1]
    return search, replay


def single(sim, group):
    """One game played from its start. reference/replay_wins.py tests stored commands with the same program."""
    step = sim.stepper(group)

    @jax.jit
    def play(state, commands, data):
        def body(c, action):
            s, live = c
            t, done, won = step(s, action[None], data)
            return (pick(live, t, s), live & ~done), (live & done, live & won)
        return jax.lax.scan(body, (state, jnp.ones(1, bool)), commands)[1]

    def wins(data, commands):  # does the game end in its goal exactly at the last command? and when does it end?
        full = np.zeros((LIMIT, 6), np.float32)
        full[:len(commands)] = commands
        done, won = map(np.asarray, play(sim.start(data, 1), jnp.asarray(full), data))
        end = int(done.argmax()) + 1 if done.any() else LIMIT
        return bool(won.any()) and end == len(commands), end
    return wins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("simulator", choices=("kinetix", "nabla"))
    p.add_argument("out", type=Path)
    p.add_argument("levels", nargs="+")
    p.add_argument("--particles", type=int, default=4096)
    p.add_argument("--tries", type=int, default=6)
    p.add_argument("--seconds", type=float, default=1e9, help="start no new try or level after this much time")
    p.add_argument("--no-panel", action="store_true")
    p.add_argument("--climb", action="store_true", help="the search prefers states with high bodies, for goals far above the start")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cached-only", action="store_true", help="nabla: fail for levels whose engine code is not in the cache")
    p.add_argument("--normal-density", action="store_true", help="diagnosis only: edit the level so that every body has density 1")
    p.add_argument("--files", type=Path, help="kinetix: read s/, m/ and l/ from this folder, with their saved gravity, "
                   "e.g. worlds/ of Kinetix v0.1.0, the first public version")
    a = p.parse_args()
    assert a.simulator == "kinetix" or not (a.files or a.normal_density)
    from scripts.kinetix_matrix_policy import schedules
    begin, made, sim, n = time.monotonic(), {}, Original(a.normal_density, a.files) if a.simulator == "kinetix" else Nabla(a.cached_only), a.particles
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.levels:
        t, row = time.monotonic(), dict(level=name, simulator=a.simulator, edited=a.normal_density, files=str(a.files or ""), won=False, tries=0, closest=float("inf"))
        if t - begin > a.seconds:
            break
        path = a.out / name.replace("/", "-")
        try:
            group, data, used = sim.level(name)
            start = sim.start(data, n)

            def program(hold):
                if (group, hold) not in made:
                    made[group, hold] = programs(sim, group, n, hold, a.climb)
                return made[group, hold]

            def outcomes(commands):  # (row, step, 6) -> 1 goal, 0 time, -1 hazard, and decisions, and paths
                full = np.zeros((n, LIMIT, 6), np.float32)
                full[:len(commands)] = commands
                done, won, xy = (np.asarray(x[:, :len(commands)]) for x in program(4)[1](start, data, jnp.asarray(full)))
                steps = np.where(done.any(0), done.argmax(0) + 1, LIMIT)
                return np.where(won.any(0), 1, np.where(steps < LIMIT, -1, 0)), steps, xy.swapaxes(0, 1)
            if not a.no_panel:
                event, steps, xy = outcomes(schedules(name))
                _, _, _, moving, _, _ = sim.look(start, data)
                np.savez_compressed(path.with_suffix(".npz"), xy=xy[:, :, np.asarray(moving[0])].astype(np.float32))
                row.update(panel=event.tolist(), panel_steps=steps.tolist())
            for i in range(a.tries):
                if time.monotonic() - begin > a.seconds:
                    break
                hold = (4, 2, 8)[i % 3]
                parent, action, goal, alive, near = map(np.asarray, program(hold)[0](start, data, jnp.asarray(used), jax.random.PRNGKey(a.seed + i)))
                row.update(tries=i + 1, closest=min(row["closest"], float(near.min())), survivors=int(alive[-1]))
                found = []
                for j, k in list(zip(*np.nonzero(goal)))[:min(100, n)]:
                    links = []
                    for u in range(j, -1, -1):
                        links.append(action[u, k])
                        k = parent[u, k]
                    commands = np.zeros((LIMIT, 6), np.float32)
                    played = np.repeat(links[::-1], hold, 0)
                    commands[:len(played)] = played
                    found.append(commands)
                if found:
                    event, steps, xy = outcomes(np.stack(found))
                    row["replayed"] = f"{int((event == 1).sum())} of {len(found)}"
                    good = [k for k in np.argsort(steps, kind="stable") if event[k] == 1]
                    if a.simulator == "kinetix":  # contacts amplify rounding, so a win can depend on the batch size. Keep one that does not
                        if (group, 0) not in made:
                            made[group, 0] = single(sim, group)
                        good = [k for k in good[:40] if made[group, 0](data, found[k][:steps[k]])[0]]
                        row["alone"] = len(good)
                    if good:
                        best = int(good[0])
                        row.update(won=True, decisions=int(steps[best]), commands=found[best][:steps[best]].tolist(),
                                   path=np.round(xy[best][:steps[best]][:, np.asarray(sim.look(start, data)[3][0])], 3).tolist())
                        break
        except Exception as e:  # one level must not stop the others
            row["error"] = repr(e)[-600:]
        row["seconds"] = round(time.monotonic() - t, 1)
        path.with_suffix(".json").write_text(json.dumps(row))
        print(json.dumps({k: (v.count(1) if k == "panel" else v) for k, v in row.items() if k not in ("commands", "path", "panel_steps")}), flush=True)


if __name__ == "__main__":
    main()
