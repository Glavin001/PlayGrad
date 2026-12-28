"""Fresh closed-loop scoring for the CPU single-level PPO diagnostics.

The reference interpreter owns time, contacts and rewards. Its only inputs from
the core process are a named layout ID and the actor's six commands each turn.
"""
from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from playgrad.files import read, write, sha


def send(stream, obj):
    print(json.dumps(obj, allow_nan=False, separators=(",",":")), file=stream, flush=True)


def native():
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    @cache
    def transition(fixed):
        env = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT,
                               None, None, fixed, auto_reset=False)
        original = env.compute_reward_info

        def preserve_event(state, contacts):
            reward, info = original(state, contacts)
            return reward, {**info, "hard_event":reward}

        env.compute_reward_info = preserve_event

        @jax.jit
        def step(state, controls, params):
            _, nxt, reward, done, info = env.step(jax.random.PRNGKey(0), state, controls, params)
            return nxt, reward, done, info["hard_event"], info["GoalR"]
        return step

    def publish(state, **info):
        def pose(body):
            return np.column_stack((body.position,body.rotation,body.velocity,body.angular_velocity))
        data=np.concatenate([pose(state.polygon),pose(state.circle)])
        send(sys.stdout, dict(body=data.tolist(), **info))

    inventory=read("locks/inventory.json")
    for line in sys.stdin:
        packet=json.loads(line)
        if "level" in packet:
            name=packet["level"]
            if name not in inventory["kinetix"] or sha(Path("upstream/Kinetix/kinetix/levels")/(name+".json")) != inventory["level_files"][name+".json"]:
                raise ValueError("Unknown or changed Kinetix level")
            state,fixed,params=load_from_json_file(name)
            advance=transition(fixed)
            publish(state,limit=int(params.max_timesteps),jax=jax.__version__)
        else:
            state,reward,done,event,won=advance(state,jnp.asarray(packet["action"],jnp.float32),params)
            publish(state,reward=float(reward),done=bool(done),event=int(event),won=bool(won))


def evaluate(root):
    from playgrad import runtime, level_epoch
    from playgrad.families import digest
    started=time.monotonic()
    if read(root/"terminal.json")["status"]!="completed":
        raise ValueError("Incomplete training run")
    training=read(root/"evaluation.json")
    if training["method"]!=level_epoch.METHOD:
        raise ValueError("Expected one or more single-level actors")
    entries=training.get("levels") or {training["task"]:training}
    if not set(entries)<=set(level_epoch.TASKS) or training.get("failed"):
        raise ValueError("Invalid panel")
    evidence={}
    env={**os.environ,"PYTHONPATH":"/work:/work/upstream/Kinetix","JAX_PLATFORMS":"cpu"}
    with subprocess.Popen([".venv-kinetix/bin/python",__file__,"--native"],text=True,
                          env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        def request(**data):
            send(proc.stdin,data)
            line=proc.stdout.readline()
            if not line:
                raise RuntimeError("Original worker stopped")
            return json.loads(line)
        try:
            for task,row in entries.items():
                if task!=row["task"] or row["updates"]!=8:
                    raise ValueError("Unrecognized checkpoint")
                actor=level_epoch._path(root,task)/"ckpt/actor_000008.npz"
                if sha(actor)!=row["actor_sha256"]:
                    raise ValueError("Actor changed")
                sim=runtime.level(task)
                reply=request(level=task.split("/",1)[1])
                limit,version=reply["limit"],reply["jax"]
                if limit!=sim.params["max_timesteps"]:
                    raise ValueError("Episode length mismatch")
                commands=[]
                rewards=[]
                for turn in range(limit):
                    pose=np.array(reply["body"])[list(sim.slots)]
                    state=dict(q=pose[:,:3].ravel(),v=pose[:,3:].ravel(),terminated=False,truncated=False)
                    if turn==0:
                        for key in ("q","v"):
                            np.testing.assert_allclose(state[key],sim.reset()[key],rtol=0,atol=1.e-5)
                    action=level_epoch.action(root,task,state)
                    commands.append(action)
                    reply=request(action=action)
                    rewards.append(reply["reward"])
                    if (reply["won"]!=(reply["event"]==1) or
                            reply["done"]!=(reply["event"]!=0 or turn+1>=limit)):
                        raise ValueError("Invalid native event or time accounting")
                    if reply["done"]:
                        break
                cpu,controls,_=level_epoch.episode(root,task,limit)
                ref=dict(steps=len(commands),event=reply["event"],success=reply["won"],
                         score=sum(rewards),controls_sha256=digest(commands))
                error=np.abs(np.subtract(commands[0],controls[0])).max()
                if error>1.e-4:
                    raise ValueError(f"Opening commands differ on {task} by {error}")
                evidence[task]=dict(original=ref,cpu=cpu,actor_sha256=sha(actor),
                                   opening_action_error=float(error),outcome_match=ref["event"]==cpu["event"])
                print(task,ref["event"],cpu["event"],ref["steps"],flush=True)
        finally:
            proc.stdin.close()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.returncode:
            raise RuntimeError("Kinetix worker failed")
    result=dict(protocol="One deterministic canonical episode per actor per engine, closed loop",
                version=version,training_sha256=sha(root/"evaluation.json"),evaluator_sha256=sha(__file__),
                seconds=time.monotonic()-started,levels=evidence,
                count=len(evidence),same_outcome=sum(r["outcome_match"] for r in evidence.values()),
                wins={key:sum(r[key]["event"]==1 for r in evidence.values()) for key in ("original","cpu")})
    write(root/"original.json",result)
    print(result["wins"],result["same_outcome"],"of",len(evidence))


if __name__=="__main__":
    if sys.argv[1]=="--native":
        native()
    else:
        evaluate(Path(sys.argv[1]))
