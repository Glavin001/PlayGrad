"""Re-evaluate selected archived PPO actors. No training or checkpoint selection for deployment."""
import argparse
from pathlib import Path
import re

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.serialization import msgpack_restore
from flax.training.train_state import TrainState
from kinetix.models import make_network_from_config
from kinetix.util import load_evaluation_levels
from kinetix.util.learning import general_eval
from kinetix.util.train_utils import make_env

from playgrad.files import read, sha, write
from reference.kinetix_family_ppo import make_config
from scripts.kinetix_family_ppo import SOURCE, overrides
from scripts.transfer_drift import applied

OUT = Path(__file__).parent
ROOT = Path("reports")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def bindings(scene):
    # Same structural test as playgrad.families.inputs, without importing MuJoCo.
    movable = {i for i, b in enumerate(scene["polygon"] + scene["circle"])
               if b["active"] and b["inverse_mass"] > 0}
    motor = {j["motor_binding"] for j in scene["joint"]
             if j["active"] and j["motor_on"] and not j["is_fixed_joint"]
             and not j.get("motor_auto") and j["motor_power"] and j["motor_speed"]
             and {j["a_index"], j["b_index"]} & movable}
    thrust = {4 + t["thruster_binding"] for t in scene["thruster"]
              if t["active"] and t["power"] and t["object_index"] in movable}
    active = sorted(motor | thrust)
    check(active and set(active) <= set(range(6)), "invalid bindings")
    return active


def build(cfg, params, static):
    env = make_env(cfg, static, params)
    net = make_network_from_config(env, params, cfg)
    tx = optax.identity()

    class Trace:
        reset = env.reset

        @staticmethod
        def step(key, state, command, p, reset):
            obs, ns, r, done, info = env.step(key, state, command, p, reset)
            return obs, ns, r, done, dict(info, command=command, reward=r)

    @jax.jit
    def replay(model, levels):
        state = TrainState.create(apply_fn=net.apply, params=model, tx=tx)
        # The outer split and aggregates mirror make_eval_fn's sole EvalSpec.
        # Keep per-attempt outputs from the upstream evaluator before averaging.
        _, subkey, _ = jax.random.split(jax.random.PRNGKey(1), 3)

        def one(key):
            return general_eval(key, Trace, params, state, levels, params.max_timesteps,
                                1, keep_states=False, return_trajectories=False)

        _, scores, ends, lengths, info = jax.vmap(one)(jax.random.split(subkey, 20))
        mask = jnp.arange(params.max_timesteps)[None, :, None] < lengths[:, None, :]
        done = info["returned_episode"]
        solved = (info["returned_episode_solved"] * done * mask).sum(axis=1) / jnp.maximum(
            1, (done * mask).sum(axis=1))
        means = dict(episode_returns=scores.mean(axis=0), episode_lengths=lengths.mean(axis=0),
                     episode_solve_rates=solved.mean(axis=0))
        return means, scores, lengths, ends, solved, info

    return replay


def summarize(rows):
    if not rows:
        return None
    answer = {"count": len(rows)}
    for key in ("steps", "score", "effort", "effort_per_step", "all_six_squared"):
        v = np.asarray([row[key] for row in rows], float)
        answer[key] = dict(mean=float(v.mean()), **dict(zip(
            ("min", "q25", "median", "q75", "max"), np.percentile(v, [0,25,50,75,100]).tolist())))
    return answer


def report(result, row, active, scale):
    means, scores, lengths, ends, solved, info = jax.device_get(result)
    delta = {k: float(v[0]) - row[k] for k, v in means.items()}
    trials = []
    for i in range(20):
        n = int(lengths[i, 0])
        col = {k: v[i, :n, 0] for k, v in info.items()}
        check(1 <= n <= 256 and ends[i, 0] == n-1 and col["returned_episode"][-1]
              and col["returned_episode_lengths"][-1] == n, "wrong episode mask")
        # Check for a hazard even on the final allowed step. Remove the dense
        # distance term in the same order as KinetixEnv.engine_step.
        dense = 0 if n == 1 else (float(col["distance"][-2]) - float(col["distance"][-1])) * scale
        hard = float(col["reward"][-1]) - dense
        check(abs(hard - round(hard)) < 1e-5 and round(hard) in (-1,0,1), "bad event")
        event = {1: "goal", -1: "hazard", 0: "timeout"}[round(hard)]
        check((event == "goal") == bool(solved[i, 0]) and
              (event != "timeout" or n == 256), "unexpected termination")
        commands = col["command"]
        check(commands.shape == (n,6) and np.isfinite(commands).all(), "bad commands")
        effort = float(np.square(applied(commands, active)).sum())
        trials.append(dict(attempt=i, outcome=event, steps=n, score=float(scores[i,0]),
                           effort=effort, effort_per_step=effort/n,
                           all_six_squared=float(np.square(np.clip(commands.astype(float),-1,1)).sum())))
    wins = [r for r in trials if r["outcome"] == "goal"]
    outcomes = {k: sum(r["outcome"] == k for r in trials) for k in ("goal","hazard","timeout")}
    return dict(update=row["update"], sha256=row["sha256"], delta=delta,
                exact=all(x == 0 for x in delta.values()) and len(wins) == row["wins"],
                outcomes=outcomes, all=summarize(trials), goals=summarize(wins), trials=trials)


def run(name, cache):
    check(re.fullmatch("kinetix-(ppo|jax2d)-prefix-[0-9]+", name), "bad run ID")
    root = ROOT/"modal"/name
    path = ROOT/"official/results"/name/"original.json"
    ref, rec = read(path), read(root/"update.json")
    level = ref["level"]
    check(sha(root/"update.json") == ref["update_sha256"] and
          ref["profile"] == rec["profile"] == "matched" and level == rec["level"] and
          ref["source"] == rec["source"] and rec["rng_verified"] and
          rec["trainer_sha256"] == sha(SOURCE/"experiments/ppo.py") and
          rec["argv"] == overrides(level, "matched"), "bad training receipt")
    cfg, params, static = make_config(level, "matched")
    check(ref["evaluation_seed"] == 1 and ref["attempts"] == cfg["eval_num_attempts"] == 20
          and ref["steps"] == params.max_timesteps == 256 and
          ref["dense_reward_scale"] == params.dense_reward_scale and
          static.num_motor_bindings == 4 and static.num_thruster_bindings == 2, "wrong protocol")
    file = SOURCE/"kinetix/levels"/(level+".json")
    check(sha(file) == read("locks/inventory.json")["level_files"][level+".json"], "scene drift")
    active = bindings(read(file)["env_state"])
    scenes, _ = load_evaluation_levels(cfg["eval_levels"], static_env_params_override=static)
    # Same matched profile for all L scenes. Share compilation across actor files.
    key = (str(params), str(static), str(cfg["action_type"]), str(cfg["observation_type"]))
    if key not in cache:
        cache[key] = build(cfg, params, static)
    rows = ref["checkpoints"]
    stop = rec.get("completed_updates", rec["stop_update"])
    check([r["update"] for r in rows] == sorted({r["update"] for r in rec["checkpoints"]})
          and rows[-1]["update"] == stop and any(r["update"] == 256 for r in rows), "coverage")
    first = next((r["update"] for r in rows if r["wins"] == 20), None)
    selected = []
    for r, item in zip(rows, rec["checkpoints"], strict=True):
        u = r["update"]
        if u not in (0, first, 256, stop):
            continue
        model = root/f"model-{u}.msgpack"
        check(item["update"] == u and sha(model) == item["params_sha256"] == r["sha256"],
              "wrong frozen model")
        entry = report(cache[key](msgpack_restore(model.read_bytes()), scenes), r, active,
                       params.dense_reward_scale)
        selected.append(entry)
        print(name, level, u, entry["outcomes"], entry["delta"], flush=True)
    write(OUT/(name+".json"), dict(
        run=name, level=level, source=rec["source"], first_perfect=first, last_update=stop,
        original_sha256=sha(path), update_sha256=ref["update_sha256"], level_sha256=sha(file),
        script_sha256=sha(__file__), upstream={p: sha(SOURCE/"kinetix"/p) for p in
            ("util/eval_utils.py","util/learning.py","environment/env.py","environment/utils.py")},
        attempts=20, evaluation_seed=1, active=active, checkpoints=selected))
    return all(row["exact"] for row in selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    cache = {}
    status = [run(name, cache) for name in parser.parse_args().runs]
    check(all(status), "one or more original readouts changed, inspect deltas")
