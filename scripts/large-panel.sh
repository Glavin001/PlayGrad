#!/bin/bash
# Each invocation runs one bounded step. No training or remote calls.
set -euo pipefail
docker compose -f compose.yaml -f scripts/paper.compose.yaml -f scripts/official_kinetix_large.compose.yaml run --rm -T \
  -e PLAYGRAD_PANEL=large dev bash -ec '
  case "$1" in
    lock) python -m scripts.transfer_panel --lock ;;
    verify) python -m scripts.transfer_panel ;;
    *) export PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src
       cores=4-7
       if [[ $1 == commands ]]; then cores=2,3; fi
       taskset -c "$cores" timeout -k 5 540 .venv-kinetix/bin/python -u -m reference.large_panel "$1" ;;
  esac
' _ "${1:?lock, episodes, verify, commands, preflight, procedural or controls}"
