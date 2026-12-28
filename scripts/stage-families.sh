#!/bin/bash
# Invoke inside dev, with CPU packages in runs/families. This command is offline.
set -euo pipefail
out=${1:?output directory}
check=${2:?family-probe, family-tape, family-windows or family-train}
shift 2
flags=()
case "$check" in
  family-train) flags+=(--family-training) ;;
  family-windows) flags+=(--family-windows) ;;
  family-tape) flags+=(--family-tape) ;;
  family-probe) ;;
  *) exit 2 ;;
esac
gamebench bundle --phase local --out "$out/bundle" "${flags[@]}" --levels "$@"
gamebench plan --check "$check" --engine candidate --bundle "$out/bundle" --out "$out/plan.json" --dry-run
(
  cd "$out/bundle"
  export PYTHONPATH=$PWD:/work/upstream/NablaEngine/src:/work/upstream/NablaPO/src
  export PYTHONDONTWRITEBYTECODE=1
  if [[ $check == family-train ]]; then
    python -B -c "from scripts.family_train import train, check"
  fi
  for id in "$@"; do
    python scripts/families_gpu.py "runs/families/$id" --cpu-check --out "../checks/$id"
  done
)
