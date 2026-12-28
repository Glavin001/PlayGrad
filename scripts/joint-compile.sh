#!/bin/bash
# Local compilation and stock cache checks. Never submit an accelerator job here.
set -euo pipefail
mkdir -p runs/cache-joint
for level in "$@"; do
  case "$level" in
    s/h2_one_wheel_car) run=transfer-wheel-001 ;;
    m/arm_left) run=transfer-arm-001 ;;
    *) exit 2 ;;
  esac
  docker run --rm --platform linux/amd64 --network none --cpus 3 --memory 7g \
    -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/runs/cache-joint:/cache" \
    -v "$PWD/runs/cache-transfer:/prior:ro" -v "$PWD/reports/modal/$run/cache.json:/prior.json:ro" \
    -v "$PWD/runs/engine-control-105:/control:ro" -v "$PWD/scripts:/work/scripts:ro" \
    -v "$PWD/playgrad:/work/playgrad:ro" -v "$PWD/locks:/work/locks:ro" \
    -v "$PWD/upstream/Kinetix/kinetix/levels:/work/upstream/Kinetix/kinetix/levels:ro" \
    -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_UNIT_CACHE=1 -e DK_BUILD_JOBS=2 -e PYTHONPATH=/control:/work \
    --entrypoint bash playgrad-cuda:candidate -ec \
    'timeout -k 5 540 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python scripts/joint_compile.py "$1"' _ "$level"
done
