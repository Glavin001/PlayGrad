#!/bin/bash
# Run inside the dev service. The saved checkpoints and shared environments are read-only.
set -euo pipefail
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
run="${1:-reports/modal/h4-control-002/control}"
out="${2:-reports/dmc-cheetah.json}"

# Install only the hashed CPU packages from the existing dm_control asset lock.
# uv verifies the ARM Linux wheels against the same hashes as the training lock.
awk '/^[a-z0-9_-]+==/ {
    selected = ($1 ~ /^(absl-py|attrs|certifi|charset-normalizer|dm-control|dm-env|dm-tree|etils|fsspec|glfw|idna|labmaze|lxml|mujoco|numpy|protobuf|pyopengl|pyparsing|requests|scipy|setuptools|tqdm|typing-extensions|urllib3|websockets|wrapt|zipp)==/)
}
selected && !/^[[:space:]]*#/ {print}' locks/cuda-linux-x86_64.txt > "$work/dmc.txt"
uv venv --quiet --python /usr/local/bin/python "$work/venv"
uv pip sync --quiet --python "$work/venv/bin/python" --require-hashes "$work/dmc.txt"
uv pip check --python "$work/venv/bin/python"
python reference/dmc_cheetah.py export "$run" "$work/releases"
MUJOCO_GL=egl PYTHONPATH=/work:/work/upstream/NablaPO/src:/work/upstream/NablaPO \
    "$work/venv/bin/python" reference/dmc_cheetah.py replay "$work/releases" "$out"
