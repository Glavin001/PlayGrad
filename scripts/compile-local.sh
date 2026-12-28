#!/bin/bash
# Optional host orchestration. Only expose disposable build files to nvcc.
set -euo pipefail
docker compose run --rm dev python scripts/emit_cuda.py
docker run --rm --network none --cpus 4 --memory 8g --entrypoint /bin/bash \
  -v "$PWD/runs/compile:/build" -w /build \
  "${PLAYGRAD_NVCC_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu24.04}" compile.sh
docker compose run --rm dev python scripts/compile-report.py
