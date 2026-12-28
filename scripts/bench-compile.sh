#!/bin/bash
# Host orchestration only. Build the exact upstream task on CPU in the Linux toolchain.
set -euo pipefail
mkdir -p runs/cache-bench
if [[ ! -d runs/engine-control-105/nablaengine-1.0.5.dist-info ]]; then
  docker compose run --rm -T dev uv pip install --target runs/engine-control-105 --no-deps nablaengine==1.0.5
fi
docker run --rm --platform linux/amd64 --network none --cpus 2 --memory 5g \
  -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/runs/cache-bench:/cache" \
  -v "$PWD/runs/engine-control-105:/control:ro" -v "$PWD/scripts:/work/scripts:ro" \
  -v "$PWD/reports/official/families/bench/assets:/assets:ro" -e DK_BUILD_JOBS=1 \
  -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_UNIT_CACHE=1 -e PYTHONPATH=/assets:/control:/work \
  --entrypoint bash playgrad-cuda:candidate -ec \
  'timeout -k 5 560 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python scripts/bench_compile.py "$@"' _ "$@"
