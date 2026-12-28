#!/bin/bash
# Public release's forest --quick tests. No network or device during compilation.
set -euo pipefail
mkdir -p runs/cache-quick
for name in "$@"; do
  case "$name" in g1|apollo|kernel|step) ;; *) exit 2 ;; esac
  docker run --rm --platform linux/amd64 --network none --cpus 4 --memory 7g \
    -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/runs/cache-quick:/cache" \
    -v "$PWD/upstream/NablaEngine-bench:/release:ro" -v "$PWD/scripts/engine_compile.py:/prepare.py:ro" \
    -e JAX_PLATFORMS=cpu -e DK_ENGINE=forest -e DK_CACHE_DIR=/cache -e PYTHONPATH=/release/src \
    --workdir /release --entrypoint bash playgrad-cuda:candidate -ec \
    'timeout -k 5 540 /emulator/qemu-x86_64-static -cpu max /opt/playgrad/bin/python /prepare.py "$1"' _ "$name"
done
