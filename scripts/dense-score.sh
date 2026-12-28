#!/bin/bash
# Two-core offline CPU scorer. Each run has an isolated result directory.
set -euo pipefail
cd /work
id=${1:?dense task ID}
[[ $id =~ ^(ppo|shac|nablapo|lr)-(92|93|94)$ ]] || exit 2
run=reports/modal/dense-$id
out=reports/dense/$id
python - "$run" <<'PY'
from pathlib import Path
import sys
from scripts.phase2 import summarize
from playgrad.files import read,sha
run = Path(sys.argv[1])
row = summarize(run,{})
if row["status"]!="completed" or row["protocol_violation"]:
    raise RuntimeError("Unverified run")
files = read(run/"task/dense.json")["files"]
if len(files)!=257 or any(sha(run/"task/ckpt"/name)!=checksum for name,checksum in files.items()):
    raise ValueError("Missing saved state")
PY
PYTHONPATH=/work:/work/upstream/Kinetix timeout -k 5 565 .venv-kinetix/bin/python reference/h4_dense.py "$run/task" "$out/dense.json"
python scripts/closed_eval.py "$run/task" --backend mujoco_cpu
