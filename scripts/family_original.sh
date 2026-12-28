#!/bin/bash
# Keep NumPy inference in the core environment and native dynamics in pinned Jax2D.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:$PWD/upstream/NablaPO/src:$PWD/upstream/NablaEngine/src"
export OPENBLAS_NUM_THREADS=1
export JAX_PLATFORMS=cpu
exec taskset -c 0-1 .venv/bin/python reference/family_eval.py "$@"
