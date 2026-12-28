#!/bin/bash
set -euo pipefail
cd /work
id=${1:?family trial}
[[ $id =~ ^(wheel|arm)-(ppo|shac|nablapo)-(90|92|93)$ ]] || exit 2
seed=${id##*-}
case "$id" in
  wheel-*) package=runs/families/s/h2_one_wheel_car ;;
  arm-*) package=runs/families/m/arm_left ;;
esac
run=reports/modal/dense-$id
out=reports/dense/$id
python - "$run" <<'PY'
from pathlib import Path
import sys
from scripts.phase2 import summarize
run = Path(sys.argv[1])
row = summarize(run,{})
if row["status"]!="completed" or row["protocol_violation"]:
    raise RuntimeError("Invalid trial receipt")
PY
mkdir -p "$out"
timeout -k 5 565 python -m reference.family_dense "$package" "$run/task" "$out/dense.json"
python scripts/family_train.py "$package" "$seed" "$run/task" --evaluate --backend mujoco_cpu
