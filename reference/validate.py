"""Frozen policy action replay in the two independent reference runtimes."""
import asyncio
import sys
from pathlib import Path

from playgrad.files import read, write


async def aim(run, task):
    from player1.gym import GymEnv
    rows = []
    async def replay(env, label, actions, seed):
        await env.reset(seed=seed)
        dx, dy = actions[str(seed)]
        obs = await env.step(dict(type="game_step_action", id="control", duration_ms=200,
                                  mouse=dict(mode="relative", dx=round(dx*1000), dy=round(dy*1000)),
                                  mouse_click={"button": "left"}))
        rows.append(dict(actor=label, seed=seed, reward=obs.reward))

    for label in ["initial", "trained"]:
        actions = read(run / f"{label}-actions.json")
        if task == "aim2d":
            # The 2D runtime preserves its previous cursor across in-place resets.
            for seed in range(10000, 10006):
                async with GymEnv("base_2d_aim") as env:
                    await replay(env, label, actions, seed)
        else:
            async with GymEnv("base_3d_aim") as env:
                for seed in range(10000, 10016):
                    await replay(env, label, actions, seed)
    return rows


def thrust(run):
    import jax
    import jax.numpy as jnp
    from kinetix.util.saving import load_from_json_file
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType

    initial, fixed, params = load_from_json_file("s/h4_thrust_aim")
    env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                           None, params, fixed, auto_reset=False)
    rows = []
    closed = read(run/"config.json")["values"]["task.family"] == "playgrad_cuda"
    for label in ["initial", "trained"]:
        if closed:
            from playgrad.inference import load
            import numpy as np
            final = read(run/"resume.json")["final_update"] if (run/"resume.json").exists() else read(run/"config.json")["values"]["run.updates"]
            predict = load(run, 0 if label == "initial" else final)
            trials = [dict(gap=float(gap)) for gap in [float(initial.polygon.position[4,0]-initial.circle.position[1,0]),
                                                       *np.linspace(.55, 1.55, 32)]]
        else:
            trials = read(run/f"{label}-actions.json")
        for i, trial in enumerate(trials):
            state = initial
            if i:
                x = initial.polygon.position[4, 0]-trial["gap"]
                state = state.replace(circle=state.circle.replace(position=state.circle.position.at[1, 0].set(x)))
            score = 0.
            for t in range(params.max_timesteps):
                if closed:
                    p, c = state.polygon, state.circle
                    obs = np.concatenate([p.position[4]-c.position[1], p.velocity[4]-c.velocity[1]])
                    strength = (predict(obs)[0]+1)/2
                else:
                    strength = trial["strength"]
                a = jnp.array([0., 0., 0., 0., strength, 0.])
                _, state, reward, done, info = env.step(jax.random.PRNGKey(t), state, a, params)
                score += float(reward)
                if done:
                    break
            rows.append(dict(actor=label, gap=trial["gap"], variant=i, steps=t+1, score=score,
                             success=bool(info["GoalR"])))
    return rows


if __name__ == "__main__":
    run = Path(sys.argv[1])
    task = read(run / "config.json")["values"]["task.env"]
    result = asyncio.run(aim(run, task)) if task in ("aim", "aim2d") else thrust(run)
    write(run / "original.json", result)
    for label in ["initial", "trained"]:
        print(label, sum(r.get("reward", r.get("success")) for r in result if r["actor"] == label))
