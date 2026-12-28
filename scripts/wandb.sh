#!/bin/bash
# Host postflight only. Training and preflights never receive this credential.
set -euo pipefail
cd "$(dirname "$0")/.."
online=0
for arg in "$@"; do
  case "$arg" in --sync|--verify) online=1 ;; esac
done
flags=(-f compose.yaml)
upload_env=()
if [[ $online == 0 ]]; then flags+=(-f scripts/player_matrix.compose.yaml); fi
if [[ $online == 1 ]]; then
  : "${PLAYGRAD_WANDB_ENTITY:?Set the owner of the private W&B project before connecting}"
  : "${WANDB_API_KEY:?Supply a W&B key through the host environment}"
  upload_env=(-e PLAYGRAD_WANDB_ENTITY -e PLAYGRAD_WANDB_PROJECT)
fi
wandb_credential() {
  if [[ $online == 0 ]]; then return; fi
  printf '%s\n' "$WANDB_API_KEY"
}
wandb_credential | env -u WANDB_API_KEY docker compose "${flags[@]}" run --rm -T ${upload_env[@]+"${upload_env[@]}"} \
  -e WANDB_MODE=online -e WANDB_SILENT=true -e WANDB_BASE_URL=https://api.wandb.ai \
  -e PYTHONPATH=/work -e HOME=/tmp -w /tmp dev \
  /work/.venv-kinetix/bin/python -c 'import os; os.chdir("/work"); from scripts.wandb_backup import main; main()' "$@"
