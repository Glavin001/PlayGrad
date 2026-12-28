#!/bin/bash
# Run from the prepared offline dev container. Both agents must already be cached.
set -euo pipefail
out=${1:?fresh output directory}
packages=$(mktemp -d)
trap 'rm -rf "$packages"' EXIT
for package in mujoco OpenGL glfw; do
    ln -s "/work/.venv/lib/python3.12/site-packages/$package" "$packages/$package"
done
PYTHONPATH="/work:/work/upstream/Kinetix:$packages" \
    .venv-kinetix/bin/python reference/positive_default.py "$out"
python -m scripts.positive_default "$out"
PYTHONPATH=/work:/work/upstream/Kinetix \
    .venv-kinetix/bin/python reference/positive_examples.py "$out" "$out/examples-original.json"
