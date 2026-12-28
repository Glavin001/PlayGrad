"""Independent paired estimates for the nine unresolved success intervals."""
import argparse
from importlib import util
from pathlib import Path
import time

import numpy as np

from playgrad.files import read, sha, write
from scripts.kinetix_matrix_cases import rng
from scripts.kinetix_matrix_policy import STRATA, signature, HORIZON
from scripts.kinetix_matrix_long import GATE, RESAMPLES, RESULT

LEVELS = ("l/chain_lander", "l/chain_thrust", "l/gears", "l/h3_car_right",
          "m/arm_hard", "m/arm_left", "m/arm_up", "m/h19_thrust_left_very_easy", "m/h6_thrust_over")
SEEDS = tuple(range(413752, 413758))
BOOTSTRAP = 413758
FIXED = 20
CHUNK = 100


def schedules(name, seed):
    # The baseline script and its one constant seed are pinned by the original
    # evidence. Give each follow-up its own module namespace so the default
    # seed in a concurrent baseline replay cannot be changed.
    spec = util.find_spec("scripts.kinetix_matrix_policy")
    sampler = util.module_from_spec(spec)
    spec.loader.exec_module(sampler)
    sampler.SEED = seed
    return sampler.schedules(name)


def panel(name):
    # Keep the 20 deterministic anchors at their original weights. Sample
    # each of the four random strata independently at six times the size.
    waves = [schedules(name, seed) for seed in SEEDS]
    parts = [waves[0][:FIXED]]
    for start, stop in STRATA.values():
        if start >= FIXED:
            parts.append(np.concatenate([wave[start:stop] for wave in waves]))
    actions = np.concatenate(parts)
    assert actions.shape == (500, HORIZON, 6)
    assert len({signature(x) for x in actions}) == 500
    return actions


def estimate(name, native, cpu):
    wins = np.column_stack((native, cpu)).astype(float)
    assert wins.shape == (500, 2)
    difference = wins[:,1]-wins[:,0]
    gen = rng(name, BOOTSTRAP)
    rates = wins[:FIXED].sum(0)/100
    draws = np.full(RESAMPLES, difference[:FIXED].sum()/100)
    for group in np.split(np.arange(FIXED, len(wins)), 4):
        rates += wins[group].mean(0)/5
        draws += gen.choice(difference[group], size=(RESAMPLES,len(group))).mean(1)/5
    ci = np.quantile(draws,[.025,.975]).tolist()
    shared = int(np.prod(wins, axis=1).sum())
    delta = float(rates[1]-rates[0])
    status = ("outside_gate" if abs(delta)>GATE+1e-12 else "no_shared_success" if not shared
              else "interval_unresolved" if max(map(abs,ci))>GATE+1e-12 else "within_sample")
    return dict(weighted_original=rates[0],weighted_port=rates[1],delta=delta,
                paired_95=ci,shared_successes=shared,status=status)


def simulate(name, actions, original):
    if original:
        from reference.kinetix_matrix_long import runner, load_from_json_file
        state, fixed, params = load_from_json_file(name)
        assert params.max_timesteps == HORIZON
        for part in np.split(actions,len(actions)//CHUNK):
            done, won, reward, xy = map(np.asarray, runner(fixed)(state,part,params))
            assert (done.sum(1)==1).all() and np.isfinite(xy).all() and np.isfinite(reward).all()
            yield done.argmax(1)+1, won.any(1), reward.sum(1)
    else:
        from scripts.kinetix_matrix_port import batch
        from playgrad.levels import Level
        level = Level(name)
        assert not level.score_pairs
        for part in np.split(actions,len(actions)//25):
            steps, events, _, reward = batch(level,part)
            yield steps, events==1, reward.sum(1)


def collect(root, backend):
    for name in LEVELS:
        start = time.monotonic()
        controls = panel(name)
        data = list(simulate(name,controls,backend=="original"))
        steps, wins, score = [np.concatenate(r) for r in zip(*data,strict=True)]
        out = root/backend/(name+".json")
        if out.exists():
            raise FileExistsError(out)
        write(out, dict(actions_sha256=signature(controls), steps=steps.tolist(), score=score.tolist(),
                        wins="".join(map(str,wins.astype(int))),seconds=time.monotonic()-start))
        print(backend, name, int(wins.sum()), round(time.monotonic()-start,2),flush=True)


def aggregate(root):
    old = read(RESULT)["levels"]
    assert sorted(k for k,v in old.items() if v["status"]=="interval_unresolved")==list(LEVELS)
    levels = {}
    for name in LEVELS:
        rows = [read(root/backend/(name+".json")) for backend in ("original","port")]
        mask = []
        for backend, row in zip(("original","port"),rows,strict=True):
            assert row["actions_sha256"]==signature(panel(name))
            assert row["wins"][:FIXED]==old[name][backend+"_success_mask"][:FIXED]
            assert len(row["steps"])==len(row["score"])==len(row["wins"])==500
            assert 1<=min(row["steps"])<=max(row["steps"])<=HORIZON and np.isfinite(row["score"]).all()
            assert set(row["wins"]) <= {"0","1"}
            mask.append(np.array(list(row["wins"]))=="1")
        levels[name]=estimate(name,*mask)
    return dict(levels=levels,original_panel_sha256=sha(RESULT),seeds=list(SEEDS),bootstrap_seed=BOOTSTRAP,
                episodes_per_level=500,fixed=FIXED,bootstrap_draws=RESAMPLES,threshold=GATE,
                sources={str(p.relative_to(root)):sha(p) for p in sorted(root.glob("*/*/*.json"))})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("original","port","report"))
    p.add_argument("out",type=Path)
    args=p.parse_args()
    if args.mode=="report":
        write(args.out/"summary.json",aggregate(args.out))
    else:
        collect(args.out,args.mode)
