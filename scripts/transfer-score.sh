#!/bin/bash
# GPU receipts are copied and verified before a separate Kinetix/Jax2D process loads them.
set -euo pipefail
id=${1:?transfer run ID}
[[ $id =~ ^transfer-[a-z0-9-]+$ ]] || exit 2
docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T dev bash -ec '
  python -m scripts.bench_receive "$1"
  run=reports/modal/$1/bench
  out=reports/official/results/$1
  level=$(python -c "import json; print(json.load(open(\"$run/policy_spec.json\"))[\"task\"][\"env\"])")
  PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src timeout -k 5 540 .venv-kinetix/bin/python \
    -m reference.official_bridge_policy "$run" --level "$level" --all --out "$out"
  python -m scripts.transfer_report "$1"
  if [[ -f reports/modal/$1/feedback/result.json ]]; then
    python -m scripts.family_report "$1"
  fi
' _ "$id"

# Capture the independent evaluation after the original GPU receipt.
if [[ ${PLAYGRAD_WANDB:-0} == 1 ]]; then
  if ! bash scripts/wandb.sh --id "$id" --sync --existing; then
    printf 'W&B evaluation backup pending. Retry with bash scripts/wandb.sh --id %q --sync\n' "$id" >&2
  fi
fi
