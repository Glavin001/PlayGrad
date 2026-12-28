#!/bin/bash
# Run inside the isolated dev service with the original suite dependencies.
set -euo pipefail
cd /work/upstream/Kinetix
export PYTHONPATH="$PWD"
export WANDB_MODE=disabled
export OPENBLAS_NUM_THREADS=1
exec timeout -k 5 540 taskset -c 0,1 /work/.venv-kinetix/bin/python -u /work/reference/kinetix_ppo.py
