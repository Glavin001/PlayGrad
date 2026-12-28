#!/bin/bash
# Execute both interpreters serially in one bounded dev container.
set -euo pipefail
out=${1:?path to the frozen panel}
timeout -k 5 420 env PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python -m scripts.positive_replay original "$out"
timeout -k 5 180 python -m scripts.positive_replay port "$out"
python -m scripts.positive_replay summarize "$out"
