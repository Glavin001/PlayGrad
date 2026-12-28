#!/bin/bash
# The upstream converted-policy evaluator uses a separate MuJoCo ABI.
set -euo pipefail
cd /work
lock=locks/dmc-evaluation-linux-$(uname -m).txt
py=/eval/venv/bin/python
if [[ ! -x $py ]]; then uv venv --python /usr/local/bin/python /eval/venv; fi
if [[ ! -f $lock ]]; then
  uv pip compile --generate-hashes --python "$py" locks/dmc-evaluation.in -o "$lock" >/dev/null
fi
uv pip sync --python "$py" --require-hashes "$lock"
uv pip check --python "$py"
"$py" - <<'PY'
from importlib.metadata import version
from dm_control import suite
from nablapo.policy import load
for task in ('swingup', 'swingup_sparse'):
    env = suite.load('cartpole', task, task_kwargs={'random': 12345 * 1000})
    print(task, env.reset().observation.keys())
print('Original scorer', version('dm-control'), version('mujoco'))
PY
