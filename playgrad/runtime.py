"""Serializable decision boundary for scripts, inspection and replay."""
import json
import math
from functools import lru_cache
from .files import read
from . import twod, threed

AIM = "player1/base_3d_aim"
AIM2D = "player1/base_2d_aim"
CRAFT = "player1/base_2d_ui_crafting"
THRUST = "kinetix/s/h4_thrust_aim"
TASKS = {AIM: "jax_cpu", AIM2D: "jax_cpu", CRAFT: "jax_cpu", THRUST: "mujoco_cpu"}
PLAYER_GAMES = {f"player1/{name}": module for module in (twod, threed) for name in module.IDS}
TASKS.update({name: "python_cpu" for name in PLAYER_GAMES})
LEVELS = tuple("kinetix/"+name for name in read("locks/inventory.json")["kinetix"]
               if "kinetix/"+name != THRUST)


@lru_cache(maxsize=8)
def level(task):
    if task == THRUST:
        return thrust()
    if task not in LEVELS:
        raise ValueError(task)
    from .levels import Level
    return Level(task.removeprefix("kinetix/"))


PLANAR = "mujoco_cpu_planar"


@lru_cache(maxsize=8)
def planar_level(task):
    if task != THRUST and task not in LEVELS:
        raise ValueError("Planar mode requires a named Kinetix task")
    from .planar import PlanarLevel
    return PlanarLevel(task.removeprefix("kinetix/"))


def physical_level(task, state):
    if state.get("backend") == PLANAR:
        sim = planar_level(task)
        for key, count, width in (("joint_impulses", len(sim.layout.links.active), 3),
                                  ("contact_impulses", len(sim.pairs), 2)):
            data = state.get(key)
            if not isinstance(data, list) or len(data) != count or any(len(row) != width for row in data):
                raise ValueError("Invalid planar impulse state")
        return sim
    if state.get("backend") is not None or "joint_impulses" in state or "contact_impulses" in state:
        raise ValueError("Unknown physics backend or untagged impulse state")
    return level(task)


@lru_cache
def thrust():
    from .physics import Thrust
    return Thrust()


@lru_cache
def aim_ops():
    import jax
    from . import aim
    return tuple(jax.jit(f) for f in (aim.reset, aim.step, aim.project))


def aim_state(s, reward=0, difficulty=1, fov_offset=0.):
    data = {key: value.tolist() for key, value in s._asdict().items()}
    projection = aim_ops()[2](s, fov_offset).tolist()
    if fov_offset:
        data["fov_offset"] = fov_offset
    if difficulty != 1:
        data["difficulty"] = difficulty
        projection[2] *= (.081 - .004*(difficulty-1)) / .081
    return dict(data, projection=projection, reward=reward, score=data["hits"],
                terminated=False, truncated=False)


def reset(task, seed=42, backend=None, *, difficulty=1):
    if task not in TASKS and task not in LEVELS:
        raise ValueError(f"No local implementation for {task}")
    local = TASKS.get(task, "mujoco_cpu")
    if backend == PLANAR and task.startswith("kinetix/"):
        local = PLANAR
    if backend is not None and backend != local:
        raise RuntimeError(f"{task} requires {local} locally. Requested {backend} is unavailable.")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be a uint32")
    maximum = (1 if task.startswith("kinetix/") else
               2 if task.endswith("arcade_planar") else
               3 if "drive_lane" in task else 5)
    if type(difficulty) not in (int, float) or not 1 <= difficulty <= maximum:
        raise ValueError(f"difficulty for {task} must be in [1,{maximum}]")
    if task in PLAYER_GAMES:
        return PLAYER_GAMES[task].reset(task.split("/")[1], seed, difficulty)
    if task == AIM:
        import jax.numpy as jnp
        return aim_state(aim_ops()[0](jnp.uint32(seed)), difficulty=difficulty)
    if task == CRAFT:
        from . import craft
        return craft.reset(seed, difficulty)
    if task == AIM2D:
        from . import aim2d
        return aim2d.reset(seed, difficulty)
    if local == PLANAR:
        return dict(planar_level(task).reset(), backend=PLANAR)
    return level(task).reset()


def bindings(action):
    """Decode the three native Kinetix action spaces before resolving shared bindings."""
    if type(action) is int:
        if not 0 <= action <= 10:
            raise ValueError("Expected a discrete control in 0..10")
        values = [0.]*6
        if action < 8:
            values[action//2] = 2*(action%2)-1.
        elif action > 8:
            values[action-5] = 1.
        return values
    if isinstance(action, dict):
        values = action.get("multi_discrete")
        if (not isinstance(values, list) or len(values) != 6 or
                any(type(v) is not int or not 0 <= v <= (2 if i < 4 else 1) for i,v in enumerate(values))):
            raise ValueError("Expected four ternary motor and two binary thruster controls")
        return [[0., 1., -1.][v] for v in values]
    return action


def step(task, state, action):
    if task in PLAYER_GAMES:
        return PLAYER_GAMES[task].step(task.split("/")[1], state, action)
    ticks = 12
    if task in (AIM2D, AIM) and isinstance(action, dict):
        from .player_clock import command_ticks
        from .player_episode import aim_control
        ticks = command_ticks(action)
        action = aim_control(task, action)
    if task == AIM2D:
        from . import aim2d
        return aim2d.step(state, action, ticks)
    if task == THRUST or task in LEVELS:
        nxt = physical_level(task, state).step(state, bindings(action))
        if state.get("backend") == PLANAR:
            nxt["backend"] = PLANAR
        return nxt
    if task == CRAFT:
        from . import craft
        return craft.step(state, action)
    if task == AIM:
        from .aim import Aim, U
        import jax.numpy as jnp
        dx, dy, click = action
        if not all(math.isfinite(v) and abs(v) <= 1000 for v in (dx, dy)) or click not in (0, 1):
            raise ValueError("invalid relative mouse action")
        s = Aim(*(U(state[k]) if k == "rng" else jnp.asarray(state[k]) for k in Aim._fields))
        difficulty = state.get("difficulty", 1)
        scales = state.get("control_response", {})
        nxt = aim_ops()[1](s, jnp.array([dx, dy])/1000., bool(click), .081 - .004*(difficulty-1),
                           scales.get("look_gain_scale", 1.), ticks)
        data = aim_state(nxt, int(nxt.hits)-state["hits"], difficulty, state.get("fov_offset", 0.))
        if scales:
            data["control_response"] = dict(scales)
        return data
    raise ValueError(task)


def replay(task, state, actions):
    rows = []
    for a in actions:
        state = step(task, state, a)
        rows.append(state)
    return rows


if __name__ == "__main__":
    import sys
    print(json.dumps([replay(**case) for case in json.load(sys.stdin)], allow_nan=False))
