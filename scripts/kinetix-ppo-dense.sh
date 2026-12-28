#!/bin/bash
# Train inside the CPU-only, offline dev container. Evaluation is a separate job.
set -euo pipefail
out=$(realpath -m "${1:-/work/runs/original-ppo-dense}")
cd /work/upstream/Kinetix
export PYTHONPATH="$PWD"
export WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1
exec timeout --kill-after=5s 540s taskset -c 0,1 /work/.venv-kinetix/bin/python -u \
  /work/reference/kinetix_ppo.py --dense "$out"
