#!/bin/bash
# After bench-compile.sh installed the upstream control wheel. CPU-only.
set -euo pipefail
cache=runs/cache-transfer
arch=sm_89
compiler=scripts/transfer_compile.py
if [[ ${1:-} == --sm90 ]]; then
  shift
  cache=runs/cache-transfer-sm90
  arch=sm_90
  compiler=scripts/transfer_sm90.py
fi
mkdir -p "$cache"
for name in "$@"; do
  [[ "$name" =~ ^[sml]/[a-z0-9_]+$ ]] || exit 2
  docker run --rm --platform linux/amd64 --network none --cpus 3 --memory 5g \
  -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/$cache:/cache" \
  -v "$PWD/runs/engine-control-105:/control:ro" -v "$PWD/scripts:/work/scripts:ro" \
  -v "$PWD/playgrad:/work/playgrad:ro" -v "$PWD/locks:/work/locks:ro" \
  -v "$PWD/upstream/Kinetix/kinetix/levels:/work/upstream/Kinetix/kinetix/levels:ro" \
  -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_UNIT_CACHE=1 -e PYTHONPATH=/control:/work \
  -e DK_ARCH="$arch" -e DK_BUILD_JOBS=3 \
  --entrypoint bash playgrad-cuda:candidate -ec \
  'timeout -k 5 540 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python "$1" "$2"' _ "$compiler" "$name"
done
