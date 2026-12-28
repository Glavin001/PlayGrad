"""CPU audit of one archived training log and fixed observations. No simulator stepping."""

import json
import subprocess
import warnings
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from playgrad.engine import batch_reset
from playgrad.families import inputs
from playgrad.files import read, sha
from playgrad.levels import Level
from playgrad.official_bridge_task import Plant
from scripts.boundary_replay import load_actor
from scripts.transfer_drift import predict

JOB = "transfer-cartpole-001"
ROOT = Path("reports/modal") / JOB
LEVEL = "l/h4_cartpole"
A, B = 1220, 2440
RESULT = Path(__file__).with_name("result.json")


def provenance():
    plan = read(ROOT / "reservation.json")["plan"]
    receipt = read(ROOT / "receipt.json")
    assert receipt["status"] == "completed" and not receipt["protocol_violation"]
    for name, digest in receipt["hashes"].items():
        assert sha(ROOT / name) == digest, name
    for name, digest in plan["files"].items():
        if name.startswith(("playgrad/", "upstream/")) or name in (
            "scripts/transfer_drift.py", "scripts/boundary_replay.py"
        ):
            assert sha(name) == digest, name
    revision = plan["official"]["revision"]
    subprocess.run(["git", "-C", "upstream/NablaPO", "diff", "--exit-code", "--quiet",
                    revision, "--", "src/nablapo"], check=True)
    return dict(job=JOB, receipt=sha(ROOT/"receipt.json"), nablapo=revision,
                log=sha(ROOT/"bench/log.jsonl"), config=sha(ROOT/"bench/config.json"))


def training(level):
    cfg = read(ROOT / "bench/config.json")["values"]
    for field, value in {
        "task.env": LEVEL, "run.seed": 0, "run.log_every": 20, "run.ckpt_every": A,
        "run.updates": 24414, "eval.actor": "ema", "eval.every": A,
        "learner.window.horizon": 8, "learner.num_envs": 512, "learner.gamma": .99,
        "learner.window.act_noise": .2, "learner.targets.enabled": True,
        "learner.targets.steps": 8, "learner.targets.windows": 1, "learner.targets.clip": 3.,
        "learner.window.cot_clip": 0., "learner.critic.value_bound": False,
        "learner.critic.epochs": 5, "learner.critic.minibatches": 4, "learner.critic.lam": .95,
        "learner.actor.input_norm": True, "learner.ema.warmup": True, "learner.ema.decay": .999,
        "sampler.start": "continue", "learner.window.mask_after_done": False,
    }.items():
        assert cfg[field] == value, field
    reset = level.reset()
    # The real bridge constructor derives the logger divisor from this level.
    # Only a reset is needed. Supplying no step function precludes rollouts.
    divisor = Plant(engine=SimpleNamespace(level=level, reset=lambda n: batch_reset(reset, n))).max_reward
    logs = [json.loads(line) for line in (ROOT/"bench/log.jsonl").read_text().splitlines()]
    assert [r["update"] for r in logs] == list(range(0, cfg["run.updates"], 20))
    for r in logs:
        count = 1 if not r["update"] else 20
        assert r["env_steps"] == 4096*(r["update"] + 1)
        assert r["rew_mean"] == r["rew/reward"] and (4096*r["term_rate"]).is_integer()
        assert len(r["critic_fit"]) == 4
        assert np.shape(r["dq_env_q"]) == (count, 3) and len(r["dq_rms"]) == count
        assert np.shape(r["clip_stats"]) == (count, 6)
    # Histories are drained after the first update and every 20 updates
    # thereafter. Their zero-based element index is the trainer's loop index.
    dq = np.concatenate([r["dq_rms"] for r in logs])
    clips = np.concatenate([r["clip_stats"] for r in logs])
    assert len(dq) == len(clips) == logs[-1]["update"] + 1
    assert (clips[:, :2] == 0).all()
    positive = [r["update"] for r in logs if r["rew_mean"] > 0]
    last = positive[-1]
    assert last == max(r["update"] for r in logs if r["actor_loss"] < 0)
    tail = [r for r in logs if r["update"] > last]
    assert all(r["actor_loss"] > 0 and r["rew_mean"] < 0 for r in tail)

    def row(r):
        return dict(index=r["update"], completed=r["update"]+1,
                    actor_loss=r["actor_loss"], grad_norm=r["grad_norm"],
                    critic_loss=r["critic_loss"], critic_fit=r["critic_fit"],
                    undiscounted_reward_per_lane=8*divisor*r["rew_mean"],
                    terminal_transitions=int(4096*r["term_rate"]))

    def interval(lo, hi):
        # Include scalar rows after checkpoint lo, through checkpoint hi.
        rows = [r for r in logs if lo <= r["update"] < hi]
        return dict(from_checkpoint=lo, to_checkpoint=hi, scalar_samples=len(rows),
                    positive_reward_samples=sum(r["rew_mean"] > 0 for r in rows),
                    median={key:float(np.median([row(r)[key] for r in rows])) for key in (
                        "actor_loss", "grad_norm", "critic_loss", "undiscounted_reward_per_lane",
                        "terminal_transitions")},
                    per_update_count=hi-lo, mean_dq_rms=float(dq[lo:hi].mean()),
                    largest_dq_rms=float(dq[lo:hi].max()), peak_index=int(dq[lo:hi].argmax()+lo),
                    mean_clip_stats=clips[lo:hi].mean(axis=0).tolist(),
                    nonfinite_target_rows=int(clips[lo:hi, -1].sum()))

    return dict(reward_divisor=divisor, scalar_rows=len(logs), last_index=logs[-1]["update"],
                last_positive_reward_index=last, negative_reward_tail_samples=len(tail),
                intervals=[interval(0, A), interval(A, B)],
                samples=[row(r) for r in logs if r["update"] in (1100,1180,1200,A,1280,1300,1320,1520,B)])


def fixed_observations(level):
    active, bindings = inputs(level)
    assert active == [0]
    policy = read(ROOT / "bench/policy_spec.json")
    files = {i:ROOT/f"bench/ckpt/actor_{i:06d}.npz" for i in (A, B)}
    actors = {i:load_actor(f, policy, i, LEVEL) for i, f in files.items()}
    nominal = read(ROOT/"bench/eval_bench_nominal.json")["results"]
    feedback = read(ROOT/"feedback/result.json")["rows"]
    assert [r["update"] for r in feedback if r["event"] == "goal"] == [A]
    trials = []
    for r in feedback:
        i = r["update"]
        if i not in files:
            continue
        path = ROOT/f"feedback/{i:06d}.npz"
        assert sha(path) == r["trace"] and sha(files[i]) == r["actor"]
        with np.load(path, allow_pickle=False) as tape:
            obs, actions = tape["observations"], tape["actions"]
        assert obs.shape == (r["steps"], 679) and actions.shape == (r["steps"], 6)
        commands = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            for w in actors:
                for norm in actors:
                    actor = copy(actors[w])
                    actor.obs_norm = actors[norm].obs_norm
                    predicted = np.stack([predict(actor, x) for x in obs])
                    if w == norm == i:
                        replay_max_delta = float(np.max(np.abs(predicted - actions)))
                    commands[w,norm] = predicted[:,0].astype(float)
        assert all(str(w.message) == "overflow encountered in exp" for w in caught)
        base = commands[A,A]
        variants = []
        for (weights, stats), motor in commands.items():
            delta = np.abs(motor-base)
            variants.append(dict(network=weights, input_stats=stats, reset=float(motor[0]),
                                 mean_abs_change=float(delta.mean()), max_abs_change=float(delta.max()),
                                 opposite_signs=int((base*motor < 0).sum()),
                                 lower=int((motor == -1).sum()), upper=int((motor == 1).sum())))
        trials.append(dict(tape=i, nominal=nominal[str(i)]["return"], feedback=r,
                           maximum_replay_delta_all_channels=replay_max_delta,
                           overflow_in_silu=bool(caught), variants=variants))
    assert len(trials) == 2
    return dict(active=active, motor_bindings=bindings[0], trials=trials)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Expected assertions enabled")
    result = provenance()
    scene = Level(LEVEL)
    result.update(training=training(scene), policy=fixed_observations(scene))
    encoded = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if RESULT.exists():
        assert RESULT.read_text() == encoded, "Archived audit differs"
    else:
        RESULT.write_text(encoded)
    print("Verified", sha(RESULT))
