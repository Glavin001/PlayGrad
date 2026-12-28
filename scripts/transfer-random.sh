#!/bin/bash
# One size at a time per container. The release level key and attempt count come from Kinetix.
set -euo pipefail
case "${1:?s or m}" in
  s) cores=4-7 ;;
  m) cores=8-11 ;;
  *) exit 2 ;;
esac
module=reference.transfer_random
if [[ ${2:-} == --controls ]]; then
  module=reference.transfer_random_controls
  set -- "$1" "${@:3}"
fi
docker compose -f compose.yaml -f scripts/paper.compose.yaml -f scripts/official_kinetix_large.compose.yaml run --rm -T \
  -e PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src dev \
  taskset -c "$cores" timeout -k 5 540 .venv-kinetix/bin/python -u -m "$module" "$@"
