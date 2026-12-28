#!/bin/bash
# Score all returned physical family checkpoints on CPU, with immutable receipt verification.
set -euo pipefail
cd /work
run=${1:?pass the verified receipt directory}
export OPENBLAS_NUM_THREADS=1
mapfile -t meta < <(python - "$run" <<'PY'
import sys
from pathlib import Path
from scripts.phase2 import summarize
row=summarize(Path(sys.argv[1]),{})
if row["status"]!="completed" or row["check"]!="family-train" or row["protocol_violation"]:
    raise ValueError("Expected a completed motor training run")
print(row["training"]["level"])
print(row["training"]["seed"])
PY
)
package="runs/families/${meta[0]}"
taskset -c 0,1 python scripts/family_train.py "$package" "${meta[1]}" "$run/task" --evaluate --backend mujoco_cpu
bash scripts/family_original.sh "$package" "$run/task"
