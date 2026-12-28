#!/bin/bash
# Model export and independent simulator scoring use distinct CPU runtimes.
set -euo pipefail
id=${1:?provide the returned run ID}
[[ $id =~ ^[a-z0-9-]+$ ]] || exit 2
docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T dev python -m scripts.bench_receive "$id"
docker compose -f compose.yaml -f scripts/dmc-original.compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T dev \
  /eval/venv/bin/python - "$id" <<'PY'
from pathlib import Path
import sys

from playgrad.files import read, write
from scripts.official_nabla import score_original, require

out = Path("reports/official/results")/sys.argv[1]
verified = read(out/"verified.json")
score = score_original(verified["task"], out/"policy")
require(score["provenance"]["checkpoint_sha256"] == verified["actor_sha256"], "wrong final checkpoint")
if (out/"original.json").exists():
    require(read(out/"original.json")["returns"] == score["returns"], "changed canonical returns")
print(score)
write(out/"original.json", score)
PY

# Capture the independent evaluation after the original GPU receipt.
if [[ ${PLAYGRAD_WANDB:-0} == 1 ]]; then
  if ! bash scripts/wandb.sh --id "$id" --sync --existing; then
    printf 'W&B evaluation backup pending. Retry with bash scripts/wandb.sh --id %q --sync\n' "$id" >&2
  fi
fi
