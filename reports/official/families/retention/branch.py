"""Cartpole diagnosis using original Kinetix and released policy inference only."""
import itertools
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from nablapo.core import checkpoint
from playgrad.files import read, sha, write
from reference import official_bridge_policy as ref
from replay import HERE, crossing, package_check, require, rows


def evaluate(policy, run, task, u, sim, out):
    with patch.object(ref, "load", return_value=policy):
        result = ref.episode(run, task, u, out, sim)
    return {k: result[k] for k in ("event", "steps", "score", "trajectory")}


def intervene(base, alternate, index, handoff=False):
    """Use alternate at one index, or from that index onward for a handoff."""
    count = 0

    def act(observation):
        nonlocal count
        current = count
        count += 1
        change = current >= index if handoff else current == index
        return (alternate if change else base)(observation)
    return act


def analyze(out):
    package_check("cheetah-run")
    data = read(HERE/"cartpole.json")
    task, run, archive, records = rows(data["run"])
    require(data["source"] == sha(HERE/"replay.py") and data["manifest"] ==
            sha(archive/"native-curve.json"), "stale swap evidence")
    focus = data["anchor"]
    next_save = next(r["update"] for r in records if r["update"] > focus)
    check = {(r["network"],r["normalization"]): r for r in data["episodes"]}
    require(check[focus, focus]["event"] == "goal" and
            check[next_save, next_save]["event"] != "goal", "no loss to analyze")
    sim = ref.simulation(task)
    updates = (focus, next_save)
    inputs = {u: checkpoint.read(run/f"ckpt/actor_{u:06d}.npz") for u in updates}
    factorial = []
    swaps = []
    handoffs = []
    for w, mean, var in itertools.product(updates, repeat=3):
        tensors = crossing(inputs[w][0], inputs[mean][0])
        variance = "actor/['obs_norm'][1]"
        tensors[variance] = inputs[var][0][variance]
        with patch.object(ref.checkpoint, "read", return_value=(tensors, inputs[w][1])):
            policy = ref.load(run, w)
        result = evaluate(policy, run, task, w, sim, out)
        if mean == var:
            require(all(check[w, mean][k] == v for k, v in result.items()), "swap mismatch")
        factorial.append(dict(network=w, mean=mean, variance=var, **result))
        print(w, mean, var, result["event"], result["steps"], flush=True)
    for base, other in (updates, updates[::-1]):
        actor, alternate = [ref.load(run, u) for u in (base, other)]
        with np.load(archive/f"{base:06d}/native.npz") as trace:
            obs, actions = trace["observations"], trace["actions"]
        for i in range(len(obs)):
            candidate = intervene(actor, alternate, i)
            result = evaluate(candidate, run, task, base, sim, out)
            with np.load(out/"native.npz") as observed:
                np.testing.assert_array_equal(observed["observations"][:i+1], obs[:i+1])
                np.testing.assert_array_equal(observed["actions"][:i], actions[:i])
                action = observed["actions"][i]
                np.testing.assert_array_equal(action, -1.0 + (alternate(obs[i])+1.0)*0.5*2.0)
                if action[0] == actions[i, 0]:
                    for key in ("event", "score", "steps"):
                        require(result[key] == check[base, base][key], "unbound command effect")
            swaps.append(dict(base=base, other=other, decision=i+1, old=float(actions[i,0]),
                              new=float(action[0]), **result))
        print("single replacements",base,[r["decision"] for r in swaps if r["base"]==base
              and r["event"] != check[base, base]["event"]], flush=True)
        for count in range(len(obs)+1):
            candidate = intervene(actor, alternate, count, handoff=True)
            result = evaluate(candidate, run, task, base, sim, out)
            with np.load(out/"native.npz") as observed:
                np.testing.assert_array_equal(observed["observations"][:count], obs[:count])
                np.testing.assert_array_equal(observed["actions"][:count], actions[:count])
                if count < len(obs):
                    np.testing.assert_array_equal(observed["observations"][count], obs[count])
                    np.testing.assert_array_equal(observed["actions"][count],
                                                  -1.0 + (alternate(obs[count])+1.0)*0.5*2.0)
            if count in (0, len(obs)):
                expected = base if count else other
                require(result["trajectory"] == check[expected, expected]["trajectory"],
                        "handoff endpoint mismatch")
            handoffs.append(dict(base=base, other=other, prefix=count, **result))
        print("winning prefixes",base,[r["prefix"] for r in handoffs if r["base"]==base
              and r["event"] == "goal"], flush=True)
    write(HERE/"branch.json", dict(source=sha(__file__), evidence=sha(HERE/"cartpole.json"),
                                   factorial=factorial, switches=swaps, handoffs=handoffs))


if __name__ == "__main__":
    from pathlib import Path
    with TemporaryDirectory() as temp:
        analyze(Path(temp))
