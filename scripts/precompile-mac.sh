#!/bin/bash
# Build genuine Linux x86-64 .so files on an ARM64 Mac, in Docker.
# Python needs AVX, supplied here by user-mode QEMU. nvcc and GCC run via Docker's translator.
set -euo pipefail
engine=${1:-control}
case "$engine" in control|candidate) ;; *) exit 2 ;; esac
work=runs/image-preflight
mkdir -p "$work/locks" "$work/scripts" "runs/cache-$engine" runs/emulator
cp locks/{sources.txt,cuda-linux-x86_64.txt} "$work/locks/"
cp scripts/sources.sh "$work/scripts/"
# Dependencies only. Python imports are exercised below under AVX-capable emulation.
sed -e '/^ENV PLAYGRAD_ENGINE/,$d' -e "s/ && python -c 'import jax, nablapo, nablaengine, mujoco'//" \
    Dockerfile.cuda > "$work/Dockerfile.cuda"
image="playgrad-cuda:$engine"
docker build --platform linux/amd64 --build-arg ENGINE="$engine" -t "$image" -f "$work/Dockerfile.cuda" "$work"
if [[ ! -x runs/emulator/usr/bin/qemu-x86_64-static ]]; then
    docker run --rm --cpus=2 --memory=2g -v "$PWD/runs/emulator:/out" -w /out debian:bookworm-slim \
      bash -ceu 'apt-get update -qq && apt-get download qemu-user-static &&
      dpkg-deb --fsys-tarfile qemu-user-static*.deb | tar -x ./usr/bin/qemu-x86_64-static'
fi
cache="runs/cache-$engine"
args=(scripts/precompile.py)
if [[ -n "${2:-}" ]]; then
  [[ "$engine" == candidate && "$2" =~ ^[sml]/[a-z0-9_]+$ && -f "runs/families/$2/manifest.json" ]] || exit 2
  cache=runs/cache-families
  args=(scripts/families_gpu.py "/families/$2" --precompile --out "/cache/$2")
fi
mkdir -p "$cache" runs/families
docker run --rm --platform linux/amd64 --network none --cpus 4 --memory 9g \
  -v "$PWD/runs/emulator/usr/bin:/emulator:ro" -v "$PWD/$cache:/cache" \
  -v "$PWD/runs/families:/families:ro" -v "$PWD/scripts:/work/scripts:ro" \
  -v "$PWD/playgrad:/work/playgrad:ro" -v "$PWD/fixtures:/work/fixtures:ro" \
  -e JAX_PLATFORMS=cpu -e DK_CACHE_DIR=/cache -e DK_UNIT_CACHE=1 \
  --entrypoint /emulator/qemu-x86_64-static "$image" -cpu max /opt/playgrad/bin/python "${args[@]}"
