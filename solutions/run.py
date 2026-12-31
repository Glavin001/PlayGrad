"""Play a level's hand-written controller, in original Kinetix or in PlayGrad's version of the level. No training, no search, no GPU.

  .venv-kinetix/bin/python -m solutions.run LEVEL [LEVEL ...]            original Kinetix (set PYTHONPATH=.:upstream/Kinetix JAX_PLATFORMS=cpu)
  .venv/bin/python -m solutions.run --ours LEVEL [LEVEL ...]             PlayGrad's level on CPU MuJoCo (set PYTHONPATH=.)
  add --describe to print the level, --trace N to print case 0 every N decisions, --picture FILE.png for six frames of case 0 (original only)

A controller is solutions/<size>_<name>.py with
  PARAMS = dict(...)                           its numbers, with a comment on what each does
  WINS = 0.9                                   the least share of the varied cases that it must win, in both games
  BALANCE = True                               optional, only where the goal is out of reach: hold out to the last decision without touching a hazard. This is
                                               not a win in the game, and the result says "aim": "balance"
  def act(t, q, v, level, memory, p):          returns six numbers: four motors in -1..1, two thrusters in 0..1
It gets the decision number t (0 to 255), q[body] = x, y, angle and v[body] = vx, vy, spin for every body id, the Layout below, a dict that is
empty at the start of each game, and PARAMS. It reacts to the state. It must not replay recorded commands or read files, and it cannot change the game.

Case 0 is the authored level and must be won. The other 16 change one thing each: 8 start after 1 to 8 random decisions, 4 scale gravity and 4 scale
motor and thruster power, by 0.9, 0.95, 1.05 and 1.1. A case whose random opening already ends the game is not counted.
"""
import argparse
import importlib
import json
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from playgrad.gravity import SAVED

LIMIT, CASES = 256, 17
SCALES = (.9, .95, 1.05, 1.1)
ROOT = Path(__file__).parents[1]


def listed(x):
    if isinstance(x, dict):
        return [listed(x[str(i)]) for i in range(len(x))] if "0" in x else {k: listed(v) for k, v in x.items()}
    return [listed(v) for v in x] if isinstance(x, list) else x


class Layout:
    """What never changes during a game."""

    def __init__(self, name):
        scene = listed(json.loads((ROOT / f"upstream/Kinetix/kinetix/levels/{name}.json").read_text()))
        s, p = scene["env_state"], scene["env_params"]
        self.gravity, self.bodies = [0., SAVED[name]] if name in SAVED else s["gravity"], []
        for i, b in enumerate(s["polygon"] + s["circle"]):
            if b["active"]:
                circle = i >= len(s["polygon"])  # some circles are saved with four unused corners
                corners = [] if circle else b["vertices"][:b["n_vertices"]]
                self.bodies.append(SimpleNamespace(
                    id=i, kind={0: "plain", 1: "green", 2: "goal", 3: "hazard"}[b["role"]], moves=b["inverse_mass"] > 0, circle=circle,
                    radius=b["radius"], corners=corners, mass=1 / b["inverse_mass"] if b["inverse_mass"] else np.inf,
                    inertia=1 / b["inverse_inertia"] if b["inverse_inertia"] else np.inf, start=[*b["position"], b["rotation"]], friction=b["friction"]))
        self.motors = [SimpleNamespace(input=j["motor_binding"], a=j["a_index"], b=j["b_index"], top_speed=j["motor_speed"] * p["base_motor_speed"],
                                       power=j["motor_power"], low=j["min_rotation"] if j["motor_has_joint_limits"] else None,
                                       high=j["max_rotation"] if j["motor_has_joint_limits"] else None, rest=j["rotation"])
                       for j in s["joint"] if j["active"] and j["motor_on"] and not j["is_fixed_joint"]]
        self.joints = [SimpleNamespace(a=j["a_index"], b=j["b_index"], at_a=j["a_relative_pos"], at_b=j["b_relative_pos"], fixed=j["is_fixed_joint"],
                                       free_limits=None if j["motor_on"] or j["is_fixed_joint"] or not j["motor_has_joint_limits"] else
                                       (j["rotation"] + j["min_rotation"], j["rotation"] + j["max_rotation"]))
                       for j in s["joint"] if j["active"]]
        self.thrusters = [SimpleNamespace(input=4 + t["thruster_binding"], body=t["object_index"], angle=t["rotation"], at=t["relative_position"],
                                          acceleration=t["power"] * p["base_thruster_power"] * (s["polygon"] + s["circle"])[t["object_index"]]["inverse_mass"])
                          for t in s["thruster"] if t["active"]]
        self.used = np.zeros(6, bool)
        self.used[[x.input for x in self.motors + self.thrusters]] = True

    def of(self, kind):
        return [b for b in self.bodies if b.kind == kind]

    def body(self, i):
        return next(b for b in self.bodies if b.id == i)

    def __str__(self):
        number = lambda x: np.round(x, 3).tolist()  # noqa: E731
        rows = [f"gravity {number(self.gravity)}   (arena: x 0..5, y 0..5, one decision = 2 steps of 1/60 s, a win = green touches goal, any green on a hazard = lost)"]
        rows += [f"body {b.id:2} {b.kind:6} {'moves' if b.moves else 'fixed'} start x,y,angle {number(b.start)} " +
                 (f"circle r {number(b.radius)}" if b.circle else f"corners {number(b.corners)}") + (f" mass {b.mass:.3f}" if b.moves else "") for b in self.bodies]
        rows += [f"joint of {j.a} at {number(j.at_a)} and {j.b} at {number(j.at_b)}{' (rigid)' if j.fixed else ''}"
                 + (f", no motor, angle({j.b}) - angle({j.a}) stays in {j.free_limits[0]:.2f}..{j.free_limits[1]:.2f}" if j.free_limits else "") for j in self.joints]
        rows += [f"motor input {m.input}: +1 drives spin of {m.b} minus spin of {m.a} toward +{m.top_speed:.1f} rad/s, power {m.power:.2f}"
                 + ("" if m.low is None else f", angle({m.b}) - angle({m.a}) - {m.rest:.2f} stays in {m.low:.2f}..{m.high:.2f}") for m in self.motors]
        rows += [f"thruster input {t.input}: pushes body {t.body} at {number(t.at)} along body angle + {t.angle:.2f} rad, {t.acceleration:.2f} units/s^2 at full power"
                 for t in self.thrusters]
        return "\n".join(rows)


def cases():
    """per case: random opening decisions, gravity scale, power scale"""
    rows = [(0, 1., 1.)] + [(k, 1., 1.) for k in range(1, 9)] + [(0, g, 1.) for g in SCALES] + [(0, 1., g) for g in SCALES]
    opening = np.random.default_rng(0).uniform(-1, 1, (CASES, 8, 6)).astype(np.float32)
    opening[..., 4:] = np.abs(opening[..., 4:])
    return rows, opening


class Original:
    made = {}

    def __init__(self, name):
        import jax
        import jax.numpy as jnp
        from kinetix.environment.env import make_kinetix_env
        from kinetix.environment.spaces import ActionType, ObservationType
        from reference.original import load_from_json_file
        state, fixed, params = load_from_json_file(name)
        self.fixed, self.params = fixed, params
        if name[0] not in self.made:
            env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False)

            def one(s, a, live, power):
                p = params.replace(base_motor_power=params.base_motor_power * power, base_thruster_power=params.base_thruster_power * power)
                _, t, _, done, info = env.step(jax.random.PRNGKey(0), s, a, p)
                return jax.tree.map(lambda x, y: jnp.where(live, x, y), t, s), done, info["GoalR"] & done
            self.made[name[0]] = jax.jit(jax.vmap(one))
        rows, _ = cases()
        self.state = jax.tree.map(lambda x: jnp.broadcast_to(x, (CASES, *jnp.shape(x))), state)
        self.state = self.state.replace(gravity=state.gravity * jnp.float32([[r[1]] for r in rows]))
        self.power = jnp.float32([r[2] for r in rows])
        self.play = self.made[name[0]]

    def look(self):
        both = lambda k: np.concatenate([np.asarray(getattr(self.state.polygon, k)), np.asarray(getattr(self.state.circle, k))], 1)  # noqa: E731
        return np.dstack([both("position"), both("rotation")]).astype(float), np.dstack([both("velocity"), both("angular_velocity")]).astype(float)

    def step(self, actions, live):
        self.state, done, won = self.play(self.state, np.float32(actions), live, self.power)
        return np.asarray(done), np.asarray(won)


class Ours:
    def __init__(self, name):
        from playgrad.levels import Level
        from playgrad.physics import load
        self.levels = []
        for _, g, power in cases()[0]:
            scene = load(name)
            scene["env_state"]["gravity"] = [x * g for x in scene["env_state"]["gravity"]]
            for k in ("base_motor_power", "base_thruster_power"):
                scene["env_params"][k] *= power
            self.levels.append(Level(name, scene=scene))
        self.states = [x.reset() for x in self.levels]

    def look(self):
        q = np.array([[[*b["position"], b["rotation"]] for b in self.levels[0].bodies]] * CASES, float)
        v, slots = np.zeros_like(q), list(self.levels[0].slots)
        q[:, slots] = [np.reshape(s["q"], (-1, 3)) for s in self.states]
        v[:, slots] = [np.reshape(s["v"], (-1, 3)) for s in self.states]
        return q, v

    def step(self, actions, live):
        done, won = np.zeros(CASES, bool), np.zeros(CASES, bool)
        for i in np.flatnonzero(live):
            s = self.states[i] = self.levels[i].step(self.states[i], actions[i].tolist())
            done[i], won[i] = s["terminated"] or s["truncated"], s["event"] == 1
        return done, won


def controller(name):
    name = name.replace("/", "_")
    if not (Path(__file__).parent / f"{name}.py").exists():
        print("no controller yet, so all inputs stay at zero")
        return SimpleNamespace(PARAMS={}, WINS=1., act=lambda *_: np.zeros(6))
    return importlib.import_module("solutions." + name)


def play(name, ours=False, trace=0, picture=None, params=None):
    level, code = Layout(name), controller(name)
    game, (rows, opening) = (Ours if ours else Original)(name), cases()
    live, won, counted, end = np.ones(CASES, bool), np.zeros(CASES, bool), np.ones(CASES, bool), np.full(CASES, LIMIT)
    memory, frames, p = [{} for _ in rows], [], SimpleNamespace(**(code.PARAMS | (params or {})))
    for t in range(LIMIT):
        q, v = game.look()
        actions = np.zeros((CASES, 6))
        for i in np.flatnonzero(live):
            free = rows[i][0]
            u = opening[i, t] if t < free else code.act(t - free, q[i].copy(), v[i].copy(), level, memory[i], p)
            u = np.asarray(u, float)
            assert u.shape == (6,) and np.isfinite(u).all(), f"act must return six finite numbers, got {u}"
            actions[i] = np.clip(u, [-1] * 4 + [0] * 2, 1) * level.used
        if trace and live[0] and t % trace == 0:
            print(f"t {t:3} action {np.round(actions[0], 2).tolist()} " + " ".join(
                f"[{b.id}] {np.round(q[0, b.id], 2).tolist()} v {np.round(v[0, b.id], 1).tolist()}" for b in level.bodies if b.moves))
        if picture and live[0]:
            frames.append(game.state)
        done, goal = game.step(actions, live)
        now = live & done
        won |= now & goal
        end[now] = t + 1
        counted &= ~(now & np.array([t < r[0] for r in rows]))
        live &= ~done
        if not live.any():
            break
    if picture:
        draw(game, frames + [game.state], picture)
    balance = getattr(code, "BALANCE", False)
    if balance:
        won = end == LIMIT
    varied = counted.copy()
    varied[0] = False
    result = dict(level=name, game="playgrad" if ours else "kinetix", aim="balance" if balance else "win", authored=bool(won[0]), decisions=int(end[0]), varied=f"{int(won[varied].sum())}/{int(varied.sum())}",
                  share=float(won[varied].mean()) if varied.any() else 1.)
    label = lambda r: f"opening {r[0]}" if r[0] else f"gravity x{r[1]}" if r[1] != 1 else f"power x{r[2]}"  # noqa: E731
    result["lost"] = [f"{label(rows[i])} ({'timeout' if end[i] == LIMIT else 'hazard at ' + str(end[i])})" for i in np.flatnonzero(varied & ~won)]
    result["ok"] = result["authored"] and result["share"] >= code.WINS
    return result


def draw(game, states, path):
    import jax
    from kinetix.render.renderer_pixels import make_render_pixels
    from PIL import Image
    show = jax.jit(make_render_pixels(game.params, game.fixed.replace(downscale=1)))
    picked = [states[int(i)] for i in np.linspace(0, len(states) - 1, 6)]
    images = [np.clip(np.rot90(np.asarray(show(jax.tree.map(lambda x: x[0], s)))), 0, 255).astype(np.uint8) for s in picked]
    Image.fromarray(np.vstack([np.hstack(images[:3]), np.hstack(images[3:])])).resize((1200, 800)).save(path)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("levels", nargs="+")
    a.add_argument("--ours", action="store_true")
    a.add_argument("--describe", action="store_true")
    a.add_argument("--trace", type=int, default=0)
    a.add_argument("--picture")
    a = a.parse_args()
    bad = 0
    for name in a.levels:
        if a.describe:
            print(name, Layout(name), sep="\n")
            continue
        try:
            r = play(name, a.ours, a.trace, a.picture)
        except Exception as e:  # one broken controller must not hide the results of the others
            traceback.print_exc()
            r = dict(level=name, ok=False, error=repr(e))
        bad += not r["ok"]
        print(json.dumps(r), flush=True)
    raise SystemExit(bool(bad))


if __name__ == "__main__":
    main()
