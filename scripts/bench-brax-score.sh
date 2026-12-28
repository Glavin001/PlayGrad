#!/bin/bash
# Host postflight for full official Brax runs. The MJX evaluator has its own CPU-only interpreter.
set -euo pipefail
cd "$(dirname "$0")/.."
id=${1:?provide the returned run ID}
[[ $# == 1 && $id =~ ^[a-z0-9-]+$ ]] || exit 2
dev=(docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T)
"${dev[@]}" dev python -m scripts.bench_receive "$id"
"${dev[@]}" -w /tmp -e PYTHONPATH=/work:/work/upstream/NablaPO/src:/work/upstream/NablaPO \
  -e MUJOCO_GL=egl dev bash -ec '
    py=/work/runs/bench-brax-venv/bin/python
    if [[ ! -x $py ]]; then
      echo "Install the isolated Brax evaluator as documented in reports/official/families/bench/README.md" >&2
      exit 1
    fi
    uv pip check --python "$py"
    exec "$py" -m reference.official_bench_families --score "/work/reports/official/results/$1"
  ' _ "$id"

# Credentials stay on the existing host backup path. Never attempt a sync on a failed evaluation.
if [[ ${PLAYGRAD_WANDB:-0} == 1 ]]; then
  if ! bash scripts/wandb.sh --id "$id" --sync --existing; then
    printf 'W&B evaluation backup pending. Retry with bash scripts/wandb.sh --id %q --sync\n' "$id" >&2
  fi
fi
