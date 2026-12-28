#!/bin/bash
# Keep evaluation off the paid worker. Verify frozen GPU actor hashes first.
set -euo pipefail
cd /work
run=${1:?receipt directory}
export OPENBLAS_NUM_THREADS=1
python - "$run" <<'PY'
import sys
from pathlib import Path
from scripts.phase2 import summarize
row = summarize(Path(sys.argv[1]),{})
if not (row["status"] == "completed" and row["check"].startswith("native-")):
    raise ValueError("Expected completed native physics pilot")
PY
python scripts/closed_eval.py "$run/task" --backend mujoco_cpu
PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python reference/h4_curve.py "$run/task" "$run/task/curve"
cp "$run/task/curve/original.json" "$run/task/original.json"
