#!/bin/bash
# Original Kinetix stepping only. Run once per size in separate offline CPU containers.
set -euo pipefail
part=${1:?catalog or size s, m, l}
shift
docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T dev bash -ec '
  export PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src
  export OPENBLAS_NUM_THREADS=1
  timeout -k 5 540 .venv-kinetix/bin/python -u -m reference.native_transfer_panel "$@"
' _ "$part" "$@"
