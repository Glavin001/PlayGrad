"""Counterfactual replay in the original game. Do not modify any weights or observations."""
import argparse
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from kinetix.environment.spaces import ContinuousActions
from kinetix.util.saving import load_from_json_file

from reference import official_bridge_policy as original
from scripts.official_nabla import package_check
from scripts.transfer_panel import check_lock, ROOT, require
from playgrad.files import read, sha, write


def play(sim, noop, select, actor=None):
    params, obs, state, step = sim
    active = np.zeros(noop.shape, bool)
    active[select] = True
    commands, observations, rewards = [], [], []
    for _ in range(params.max_timesteps):
        observations.append(np.asarray(obs))
        if actor is None:
            command = noop
        else:
            a = -1.0 + (actor(obs) + 1.0) * 0.5 * 2.0
            command = np.where(active, a, noop)
        commands.append(command)
        obs, state, reward, done, info = step(state, jnp.asarray(command))
        rewards.append(float(reward))
        if bool(done):
            break
    require(bool(done) and bool(info["returned_episode"]) and
            len(commands) == int(info["returned_episode_lengths"]), "No completed original episode")
    score = float(info["returned_episode_returns"])
    np.testing.assert_allclose(score, sum(rewards), rtol=0, atol=5e-6)
    return dict(won=bool(info["returned_episode_solved"]), steps=len(commands), score=score), dict(
        actions=np.asarray(commands), observations=np.asarray(observations), rewards=np.asarray(rewards))


def run(out):
    lock = check_lock()
    package_check("cheetah-run")
    summary = read(ROOT/"summary.json")
    jobs = summary["runs"]
    loaded = {job:original.load(Path("reports/modal")/job/"bench", task["checkpoints"]["final"]["update"])
              for job,task in lock["runs"].items()}
    cases, cache = {}, {}
    for name in lock["levels"]:
        if name in summary["incompatible"]:
            continue
        base, fixed, params = load_from_json_file(name)
        noop = np.asarray(ContinuousActions(params, fixed).noop_action())
        params, obs, state, step = original.simulation(name)
        data = read(Path("upstream/Kinetix/kinetix/levels")/(name+".json"))
        key = repr((data["static_env_params"],data["env_params"]))
        sim = (params, obs, state, cache.setdefault(key, step))
        idle, baseline = play(sim, noop, [])
        cases[name] = dict(noop=idle, restricted={})
        traces = {"noop_"+k:v for k,v in baseline.items()}
        for job, task in jobs.items():
            if name not in task["cases"]:
                continue
            row = task["cases"][name]
            result, restricted = play(sim, noop, task["active"], loaded[job])
            # Disjoint bindings have no physical influence. Cover both cases on the original stepper.
            if not row["shared"]:
                for field in ("observations","rewards"):
                    np.testing.assert_array_equal(restricted[field],baseline[field])
            if row["shared"] == row["active"]:
                with np.load(ROOT/"episodes"/job/name/"final/native.npz") as old:
                    for field in ("observations","rewards"):
                        np.testing.assert_array_equal(restricted[field],old[field])
            cases[name]["restricted"][job] = result
            traces.update({job+"_"+k:v for k,v in restricted.items()})
        file = out/(name+".npz")
        file.parent.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(file, **traces)
        cases[name]["trace_sha256"] = sha(file)
        print(name, "idle", idle["won"], "restricted", [k for k,v in cases[name]["restricted"].items() if v["won"]], flush=True)
    write(out/"results.json", dict(cases=cases, source=sha(__file__), summary=sha(ROOT/"summary.json")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT/"commands")
    run(parser.parse_args().out)
