#!/bin/bash
# Pass only the verified bundle and plan to the isolated Modal CLI. The credential volume
# is read-only and only mounted for an explicitly requested submission or retrieval.
set -euo pipefail
bundle=${1:?usage: bash scripts/modal.sh BUNDLE PLAN [--execute --id NAME --max-usd NUMBER]}
plan=${2:?provide an offline plan}
shift 2
flags=(--network none)
run_id=""
previous=""
live=0
for arg in "$@"; do
  case "$arg" in --id=*) run_id=${arg#*=} ;; esac
  if [[ "$previous" == --id ]]; then run_id=$arg; fi
  previous=$arg
  if [[ "$arg" == --execute || "$arg" == --recover ]]; then
    live=1
    flags=(-v "${PLAYGRAD_MODAL_VOLUME:-playgrad-modal-config}:/config:ro" -e MODAL_CONFIG_PATH=/config/modal.toml)
  fi
done
mkdir -p runs/modal-ledger
if [[ -f reports/modal/billing.json ]]; then
  flags+=(-v "$PWD/reports/modal/billing.json:/posted.json:ro")
fi
status=0
env -u WANDB_API_KEY docker run --rm --cpus 2 --memory 3g "${flags[@]}" \
  -v "$PWD/scripts/modal_run.py:/launch.py:ro" -v "$PWD/$bundle:/bundle:ro" \
  -v "$PWD/$plan:/plan.json:ro" -v "$PWD/runs/modal-ledger:/ledger" \
  -v "$PWD/${PLAYGRAD_PREBUILT:-runs/cache-control}:/prebuilt:ro" \
  --entrypoint python "${PLAYGRAD_MODAL_IMAGE:-playgrad-modal-cli:1.6.2}" /launch.py "$@" || status=$?
# This host action sees only the retrieved result. It cannot start a GPU job.
if [[ $live == 1 && ${PLAYGRAD_WANDB:-0} == 1 && $run_id =~ ^[a-z0-9][a-z0-9-]{2,60}$ &&
      -f "runs/modal-ledger/$run_id/receipt.json" ]]; then
  if ! bash scripts/wandb.sh --ledger "$run_id" --sync; then
    printf 'W&B backup pending. Local receipt retained. Retry with bash scripts/wandb.sh --ledger %q --sync\n' "$run_id" >&2
  fi
fi
exit "$status"
