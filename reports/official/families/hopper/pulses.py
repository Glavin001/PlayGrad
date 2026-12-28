"""Manual pulse viewer. All moves start from the canonical Hopper or a legal prefix."""
from itertools import product
import sys

import jax
import jax.numpy as jnp
from kinetix.environment.env import make_kinetix_env
from kinetix.environment.spaces import ActionType, ObservationType
from kinetix.util.saving import load_from_json_file
import numpy as np

LEVEL = "l/mjc_hopper"
PULSES = [(a,b,c,0,0,0) for a,b,c in product((-1,0,1), repeat=3)]
KEY = jax.random.PRNGKey(0)


def start(name=LEVEL, action_type=ActionType.CONTINUOUS, observation=ObservationType.SYMBOLIC_FLAT):
    state, fixed, params = load_from_json_file(name)
    env = make_kinetix_env(action_type, observation, None, None, fixed, auto_reset=False)
    _, state = env.reset(KEY, params, override_reset_state=state)
    return state, env, params


def run():
    state, env, params = start()
    path = [(state, False, [])]

    def advance(state, action):
        _, nxt, reward, done, info = env.step(KEY, state, action, params)
        p = nxt.polygon
        return nxt, (done, info["GoalR"], p.position[4], p.position[7],
                     p.velocity[4], p.rotation[4], p.angular_velocity[4])

    # Each preview branch is just the same native decision repeated.
    @jax.jit
    def explore(current):
        def hold(cmd):
            return jax.lax.scan(advance, current, jnp.tile(cmd, (12,1)))[1]
        return jax.lax.map(hold, jnp.asarray(PULSES, jnp.float32))

    for line in sys.stdin:
        if line.startswith("undo"):
            if len(path) > 1:
                path.pop()
        elif line.startswith("quit"):
            break
        elif not line.startswith("show"):
            for spec in line.strip().split():
                i, n = map(int, spec.split("/"))
                if not (0 <= i < len(PULSES) and 0 < n <= params.max_timesteps):
                    raise ValueError("Expected a valid pulse ID and hold duration")
                state, done, moves = path[-1]
                for _ in range(n):
                    if done:
                        break
                    state, (done, won, *_) = advance(state, jnp.asarray(PULSES[i], jnp.float32))
                path.append((state, bool(done), moves + [spec]))
        state, done, moves = path[-1]
        p = state.polygon
        print(int(state.timestep), " ".join(moves), "head", np.round(p.position[4],3),
              "foot", np.round(p.position[7],3), "vel", np.round(p.velocity[4],3),
              "rot", np.round(p.rotation[4:8],2), "done", done)
        if done:
            print("goal" if won else "no goal")
        else:
            d,w,x,f,v,r,a = jax.device_get(explore(state))
            print("id  xyz   4:head   8:head  12:head 12:foot   vx vy  angle")
            for i, cmd in enumerate(PULSES):
                def fmt(xy):
                    return ",".join(str(round(float(y)*100)) for y in xy)
                j = int(np.argmax(d[i])) if d[i].any() else 11
                print(i, "".join("-0+"[1+k] for k in cmd[:3]),
                      *(fmt(x[i,min(t,j)]) for t in (3,7,11)),fmt(f[i,j]),fmt(v[i,j]),
                      round(float(r[i,j]),2),("goal" if w[i,j] else "hit")+str(j+1) if d[i,j] else "")
        print("ready", flush=True)


if __name__ == "__main__":
    run()
