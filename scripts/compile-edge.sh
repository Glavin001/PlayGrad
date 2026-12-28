#!/bin/bash
# Reuse the same CPU container as the Kinetix builds. The official JAX FFI cache
# recognizes identical code and constants across the moving and stationary cases.
set -euo pipefail
cache=runs/cache-edge
mkdir -p "$cache"
cp runs/cache-candidate/libdk_rays_jax_sm_89_*.so "$cache/"
docker run --rm --platform linux/amd64 --network none --cpus 4 --memory 9g \
  -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/$cache:/cache" \
  -v "$PWD/scripts:/work/scripts:ro" -v "$PWD/playgrad:/work/playgrad:ro" -v "$PWD/fixtures:/work/fixtures:ro" \
  -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_UNIT_CACHE=1 \
  --entrypoint bash playgrad-cuda:candidate -ec '
    for start in stationary blocked rolling; do
      for friction in low high; do
        timeout -k 5 900 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python scripts/edge_gpu.py \
          --precompile --start "$start" --friction "$friction" --out "/cache/$start-$friction"
      done
    done'
