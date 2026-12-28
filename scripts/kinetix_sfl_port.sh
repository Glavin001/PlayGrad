#!/usr/bin/env bash
set -euo pipefail
# Share only the pinned MuJoCo packages, without changing either locked environment.
packages=$(mktemp -d)
trap 'rm -rf "$packages"' EXIT
for package in mujoco OpenGL glfw; do
    ln -s "/work/.venv/lib/python3.12/site-packages/$package" "$packages/$package"
done
export PYTHONPATH="/work:/work/upstream/Kinetix:$packages"
if [[ "${1:-}" == "--check-actions" ]]; then
    .venv-kinetix/bin/python reference/kinetix_sfl_prefix.py
    exit
fi
for size in s m l; do
    if [[ ! -e "runs/kinetix-sfl/sfl-paper/manifolds/$size-cpu.json" || ! -e "runs/kinetix-sfl/sfl-1m-envs/manifolds/$size-cpu.json" ]]; then
        .venv-kinetix/bin/python reference/kinetix_sfl_port.py both "$size"
    fi
done
