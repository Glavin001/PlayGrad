#!/bin/bash
# A diagnostic for the time-limited Walker Run archive. Never creates verified.json.
set -euo pipefail
docker compose -f compose.yaml -f scripts/dmc-original.compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T dev /eval/venv/bin/python - <<'PY'
from pathlib import Path
import json, warnings
import numpy as np
from nablapo.policy import Policy
from nablapo.policy.spec import flat_params
from playgrad.files import read, sha, write
from scripts.official_nabla import original_scorer, BATCH, EPISODES, SEED, UPDATES, VERSION, SHA, DMC

job = 'bench-walker-run-001'
folder = Path('reports/modal')/job
receipt = read(folder/'receipt.json')
assert receipt['status'] == 'timed_out' and not (folder/'bench/DONE').exists()
for name, digest in receipt['hashes'].items():
    assert sha(folder/name) == digest
spec = read(folder/'bench/policy_spec.json')
task = spec['task']['env']
assert task == 'walker-run' and spec['provenance']['library_version'] == VERSION
evaluate, name, versions = original_scorer(task)
def score(kind):
    path = max((folder/'bench/ckpt').glob(kind+'_*.npz'))
    with np.load(path) as archive:
        meta = json.loads(archive['__meta__'].tobytes())
        n = meta['update']
        assert meta['format'] == 'nablapo.ckpt/1' and n < UPDATES and n * BATCH == meta['env_steps']
        assert path.name == f'{kind}_{n:06d}.npz'
        if kind == 'actor':
            assert meta['actor'] == 'ema'
            prefix = 'actor/'
        else:
            assert meta['n_ema'] == n
            prefix = 'actor_ema/'
        net = [[archive[f"{prefix}['net'][{i}][{j}]"] for j in range(2)]
               for i in range(1+len(spec['network']['hidden']))]
        obs = tuple(archive[f"{prefix}['obs_norm'][{i}]"] for i in range(2))
        actor = Policy(spec, flat_params(dict(net=net,obs_norm=obs)))
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter('once', RuntimeWarning)
        returns = list(map(float,evaluate(name,actor,EPISODES,SEED)))
    assert len(returns) == EPISODES and np.isfinite(returns).all()
    result = dict(task=task, complete=False, status='timed_out', episodes=EPISODES, seed=SEED,
                  versions=versions, evaluator_sha256=SHA[DMC], returns=returns, mean_return=float(np.mean(returns)),
                  warnings=[str(w.message) for w in observed if issubclass(w.category,RuntimeWarning)],
                  provenance=dict(update=n,env_steps=n*BATCH,actor='ema',checkpoint_sha256=sha(path),kind=kind))
    print(kind,n,result['mean_return'])
    return result

result = score('actor')
result['last_full_state'] = score('full')
out = Path('reports/official/results')/job/'original.json'
if out.exists():
    assert read(out) == result
write(out,result)
PY
