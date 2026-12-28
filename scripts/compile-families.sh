#!/bin/bash
# Serial, CPU-only Linux build. Reuse the per-unit nvcc cache and never share it with a GPU process.
set -euo pipefail
cache=runs/cache-families
mkdir -p "$cache"
if [[ $# == 0 ]]; then
  set -- s/h2_one_wheel_car m/arm_left l/h4_cartpole l/gears l/chain_lander l/mjc_hopper l/hard_pinball
fi
for level in "$@"; do
  [[ "$level" =~ ^[sml]/[a-z0-9_]+$ && -f "runs/families/$level/manifest.json" ]] || exit 2
  echo "Building $level"
  docker run --rm --platform linux/amd64 --network none --cpus 4 --memory 9g \
    -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/$cache:/cache" \
    -v "$PWD/runs/families:/families:ro" -v "$PWD/scripts:/work/scripts:ro" \
    -v "$PWD/playgrad:/work/playgrad:ro" -v "$PWD/fixtures:/work/fixtures:ro" \
    -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_UNIT_CACHE=1 \
    --entrypoint bash playgrad-cuda:candidate -ec \
    'timeout -k 5 900 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python scripts/families_gpu.py "/families/$1" --precompile --out "/cache/$1"' \
    _ "$level"
done
