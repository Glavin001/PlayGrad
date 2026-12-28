#!/usr/bin/env bash
set -euo pipefail
# The existing policy loader imports the MuJoCo port. Reuse its installed modules
# in a temporary search path, leaving both Python environments intact.
packages=$(mktemp -d)
trap 'rm -rf "$packages"' EXIT
for package in mujoco OpenGL glfw; do
    ln -s "/work/.venv/lib/python3.12/site-packages/$package" "$packages/$package"
done
export PYTHONPATH="/work:/work/upstream/Kinetix:$packages"
.venv-kinetix/bin/python reference/positive_sfl.py "${1:-reports/planar-positive}"
