#!/bin/bash
# Inside Docker. Each backend sees the same arrays with no network access.
set -euo pipefail
out=${1:?new output directory}
mkdir "$out"
timeout --kill-after=5 480 env PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python -m scripts.projected_steps original "$out"
timeout --kill-after=5 80 python -m scripts.projected_steps port "$out"
python -m scripts.projected_steps report "$out"
