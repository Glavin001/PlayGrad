#!/bin/bash
# Run inside the dev service with the pinned Kinetix release interpreter.
set -euo pipefail
out=${1:?choose a fresh export folder}
test ! -e "$out"
export PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src
taskset -c 0,1 .venv-kinetix/bin/python -m scripts.transfer_export "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
packages=$(.venv-kinetix/bin/python -c 'import numpy; from pathlib import Path;print(Path(numpy.__file__).parent.parent)')
ln -s "$packages/numpy" "$tmp/numpy"
ln -s "$packages/numpy.libs" "$tmp/numpy.libs"
export PYTHONPATH=$tmp:/work/upstream/NablaPO/src
for item in "$out"/*; do
    root=reports/official/cross-level
    if [[ $item == */transfer-large-001 ]]; then root=$root/large; fi
    taskset -c 0 .venv-kinetix/bin/python -S scripts/transfer_infer.py "$item" --panel "$root" > "$item/timing.json"
done
