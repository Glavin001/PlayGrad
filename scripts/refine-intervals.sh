#!/bin/bash
# Run inside the local two-core CPU container.
set -euo pipefail
out=${1:?new output directory}
mkdir "$out"
timeout --kill-after=5 530 env PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python -m scripts.refine_intervals original "$out"
timeout --kill-after=5 530 python -m scripts.refine_intervals port "$out"
python -m scripts.refine_intervals report "$out"
