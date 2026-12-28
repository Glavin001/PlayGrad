#!/bin/bash
# Use isolated CPU-only release image and separate input/output paths.
set -euo pipefail
mkdir -p runs/cache-half-cheetah runs/half-cheetah
docker run --rm --platform linux/amd64 --network none --cpus 2 --memory 5g \
  -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/runs/cache-half-cheetah:/cache" \
  -v "$PWD/runs/families:/families:ro" -v "$PWD/runs/half-cheetah:/cases" \
  -v "$PWD/scripts:/work/scripts:ro" -v "$PWD/playgrad:/work/playgrad:ro" \
  -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_UNIT_CACHE=1 -e DK_BUILD_JOBS=2 \
  --entrypoint bash playgrad-cuda:candidate -ec \
  'timeout -k 5 570 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python scripts/half_cheetah_primitive.py'
