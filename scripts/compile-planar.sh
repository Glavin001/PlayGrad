#!/bin/bash
# Use the existing x86-64 CPU cross-build environment. No cloud calls.
set -euo pipefail
cache=runs/cache-planar
mkdir -p "$cache"
cp runs/cache-families/libdk_rays_jax_*.so "$cache/"
for level in "$@"; do
  [[ "$level" =~ ^[sml]/[a-z0-9_]+$ ]] || exit 2
  docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T dev \
    python -m scripts.planar_build "runs/families/$level" "runs/planar/$level"
  docker run --rm --platform linux/amd64 --network none --cpus 3 --memory 7g \
    -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/$cache:/cache" \
    -v "$PWD/runs/families:/families:ro" -v "$PWD/runs/planar:/planar:ro" \
    -v "$PWD/scripts:/work/scripts:ro" -v "$PWD/playgrad:/work/playgrad:ro" \
    -v "$PWD/fixtures:/work/fixtures:ro" \
    -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_UNIT_CACHE=1 \
    --entrypoint bash playgrad-cuda:candidate -ec \
    'timeout -k 5 900 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python scripts/planar_build.py "/families/$1" "/planar/$1" --compile "/cache/$1"' \
    _ "$level"
done
