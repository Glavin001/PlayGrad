"""Seeded online Kinetix proposals and learnability sampling. No reference imports."""
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

MODES = ("list", "empty", "dummy", "locomotion", "random", "random_all")
MUTATIONS = ("add", "attach", "remove", "remove_joint", "add_thruster", "remove_thruster",
             "role", "fixture", "gravity", "position", "size", "rotation", "permute", "random")


def _worker(request):
    root = Path(__file__).resolve().parents[2]
    cmd = [str(root/".venv-kinetix/bin/python"), "-m", "playgrad.procedural.worker"]
    result = subprocess.run(cmd, input=json.dumps(request, allow_nan=False), text=True,
                            env=dict(os.environ, PYTHONPATH=str(root), JAX_PLATFORMS="cpu"),
                            capture_output=True, cwd=root)
    if result.returncode:
        raise RuntimeError(f"Generator exited with {result.returncode}\n{result.stderr}")
    return json.loads(result.stdout)


def noop(scene, steps):
    """First terminal decision of the MuJoCo port under zero inputs."""
    from playgrad.levels import Level
    level = Level("filter", scene=scene)
    state = level.reset()
    for _ in range(steps):
        state = level.step(state, [0.]*6)
        if state["terminated"] or state["truncated"]:
            break
    done = state["terminated"] or state["truncated"]
    solved = done and state["reward"] > .5
    return dict(steps=state["step"], event=state["event"], reward=state["reward"],
                weight=.001 if solved else 1.)


def sample(mode="random", *, size=None, seed=0, count=1, seeds=None, levels=(), mutations=(),
           filter_steps=0, ratio=2, log=None, split_root=False, _submit=None):
    """Return portable scenes. Explicit seeds are independent and replayable in any order.

    With split_root=True a single seed is split as in the native batched sampler.
    Filtered batches always split the root. The log includes selected level RNGs.
    List resets accept level IDs or previously returned scenes. Mixed lists pad
    to their largest capacities. A .permuteN suffix uses the upstream list-index key.
    """
    if mode not in MODES or size not in (None, "s", "m", "l"):
        raise ValueError("unknown generator mode or size")
    if not set(mutations) <= set(MUTATIONS):
        raise ValueError("unknown mutation")
    if mode == "list" and not levels:
        raise ValueError("list mode requires levels")
    if mode != "list" and levels:
        raise ValueError("levels are only used in list mode")
    if size is None and mode != "list":
        size = "s"
    if seeds is not None and (filter_steps or split_root):
        raise ValueError("use the root seed for a split or filtered batch")
    if filter_steps or split_root:
        seeds = []
    elif seeds is not None:
        seeds = list(map(int, seeds))
        count = len(seeds)
    else:
        seeds = list(range(seed, seed + count))
    if count <= 0 or filter_steps < 0 or ratio < 1 or not all(0 <= s < 2**32 for s in [seed, *seeds]):
        raise ValueError("invalid batch or seed range")
    from playgrad.physics import load
    request = dict(seed=seed, seeds=seeds, mode=mode, size=size, count=count, split_root=split_root,
                   mutations=list(mutations), filter_steps=filter_steps, ratio=ratio)
    scenes = []
    for level in levels:
        if isinstance(level, str):
            name, permute = re.subn(r"\.permute\d+$", "", level.removesuffix(".json"))
            scene = load(name)
            if permute:
                scene["_permute_list"] = True
        else:
            if "playgrad" in level or isinstance(level["static_env_params"]["screen_dim"], dict):
                # Support numeric-key JSON exports, including the ID/automatic-motor metadata.
                from .authored import prepare
                scene = prepare(level)
            else:
                scene = level
        scenes.append(scene)
    result = (_submit or _worker)(dict(request, scenes=scenes))
    rows = result["candidates"]
    candidates = [row.pop("scene") for row in rows]
    if filter_steps:
        import jax
        import jax.numpy as jnp
        for scene, row in zip(candidates, rows, strict=True):
            row.update(noop(scene, filter_steps))
        p = jnp.asarray([row["weight"] for row in rows])
        p /= p.sum()
        for row, weight in zip(rows, p.tolist(), strict=True):
            row["initial_probability"] = weight
        key = jnp.asarray(result["choice_key"], dtype=jnp.uint32)
        selected = jax.random.choice(key, len(rows), (count,), replace=False, p=p).tolist()
    else:
        selected = list(range(len(rows)))
    if log is not None:
        log.update(request, candidates=rows, selected=selected, choice_key=result["choice_key"],
                   level_rngs=[result["level_rngs"][i] for i in selected],
                   filter_backend="mujoco_cpu" if filter_steps else None)
    return [candidates[i] for i in selected]


def mutate(scene, *operations, seed=0):
    """Apply a reproducible sequence. Eligibility masks may legitimately leave a scene unchanged."""
    return sample("list", levels=[scene], mutations=operations or ["random"], seed=seed)[0]


def learnability(successes, episodes, correction=True):
    """Kinetix SFL score and solve-rate tie break from experiments/sfl.py."""
    if not 0 <= successes <= episodes:
        raise ValueError("invalid episode counts")
    p = successes/max(1, episodes)
    score = p*(1-p)
    if correction:
        score *= episodes/(episodes+1)
    return dict(solved_fraction=p, learnability=score, rank=score+.001*p)


class Curriculum:
    """Seed sampler for either uniform training or SFL with a fixed replay fraction.

    The caller evaluates candidate seeds with the current policy and returns ordered
    (successes, episodes) pairs. Logs contain all seeds needed to replay a comparison.
    """
    def __init__(self, seed, *, candidates=0, keep=0, refresh=50, replay=.5, correction=True,
                 train_size=None):
        if not (0 <= keep <= candidates and 0 <= replay <= 1 and refresh > 0):
            raise ValueError("invalid SFL configuration")
        if candidates and not keep:
            raise ValueError("keep at least one candidate or use uniform sampling")
        self.rng = np.random.default_rng(seed)
        self.candidates, self.keep = candidates, keep
        self.refresh, self.replay, self.correction = refresh, replay, correction
        self.buffer, self.log = [], []
        self.train_size = train_size
        if train_size is None:
            self.low, self.span = 0, 2**32
        else:
            from .partition import seed_for
            self.low, self.span = seed_for(train_size, "train", 0), 2**24

    def _fresh(self, n):
        return self.rng.integers(self.low, self.low+self.span, n).tolist()

    def draw(self, count, evaluate=None):
        if count <= 0:
            raise ValueError("empty batch")
        step = len(self.log)
        refreshed = bool(self.keep and step % self.refresh == 0)
        rows = []
        if refreshed:
            if evaluate is None:
                raise ValueError("SFL refresh requires policy evaluation")
            seeds = self._fresh(self.candidates)
            for i, (seed, (successes, episodes)) in enumerate(zip(seeds, evaluate(seeds), strict=True)):
                rows.append(dict(seed=seed, index=i, successes=int(successes), episodes=int(episodes),
                                 **learnability(int(successes), int(episodes), self.correction)))
            self.buffer = sorted(rows, key=lambda r: r["rank"])[-self.keep:]
            selected = {row["index"] for row in self.buffer}
            for row in rows:
                row["replay_probability"] = 1/self.keep if row["index"] in selected else 0.
        n = int(count*self.replay) if self.keep else 0
        replay = [self.buffer[i]["seed"] for i in self.rng.integers(0, self.keep, n)] if n else []
        fresh = self._fresh(count-n)
        batch = fresh + replay
        self.log.append(dict(step=step, refreshed=refreshed, candidates=rows,
                             buffer=[r["seed"] for r in self.buffer], seeds=batch,
                             replay_fraction=n/count, fresh_count=len(fresh),
                             replay_slot_probability=1/self.keep if n else 0.,
                             fresh_seed_probability=1/self.span))
        if self.train_size is not None:
            self.log[-1].update(size=self.train_size, split="train")
        return batch
