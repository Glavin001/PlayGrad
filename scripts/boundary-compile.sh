#!/bin/bash
# Host-built CUDA libraries only. No driver, network or accelerator is attached.
set -euo pipefail
mkdir -p runs/cache-boundary
docker run --rm --platform linux/amd64 --network none --cpus 2 --memory 4g \
  -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/runs/cache-boundary:/cache" \
  -v "$PWD/runs/cache-transfer:/prior:ro" -v "$PWD/reports/modal/transfer-h4-001/cache.json:/prior.json:ro" \
  -v "$PWD/runs/engine-control-105:/control:ro" -v "$PWD/scripts:/work/scripts:ro" \
  -v "$PWD/playgrad:/work/playgrad:ro" -v "$PWD/locks:/work/locks:ro" \
  -v "$PWD/upstream/Kinetix/kinetix/levels:/work/upstream/Kinetix/kinetix/levels:ro" \
  -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_BUILD_JOBS=2 -e PYTHONPATH=/control:/work \
  --entrypoint bash playgrad-cuda:candidate -ec \
  'timeout -k 5 570 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python scripts/boundary_compile.py'
