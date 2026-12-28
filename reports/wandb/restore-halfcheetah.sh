#!/bin/bash
# Run from the repository root after downloading the verified W&B archive.
set -euo pipefail
dev=(docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T)
"${dev[@]}" dev python - <<'PY'
import json, re
from pathlib import Path
from zipfile import ZipFile
from playgrad.files import read, sha
from scripts.wandb_backup import verify_bundle

download = Path("runs/restore-halfcheetah")
job = "transfer-halfcheetah-001"
entry, = [r for r in read("reports/wandb/families-verified.json")["runs"] if r["id"] == job]
archive = download/"training.zip"
assert verify_bundle(archive,entry["sha256"]) == entry["files"]
dest = download/"isolated"
dest.mkdir()
with ZipFile(archive) as z:
    files = json.loads(z.read("manifest.json"))["files"]
    inputs = [s for s in files if re.fullmatch(
        f"reports/modal/{job}/bench/" + r"(policy_spec\.json|ckpt/actor_[0-9]{6}\.npz)", s)]
    assert len(inputs) == 19, inputs
    for name in inputs:
        assert sha(z.extract(name,dest)) == files[name]["sha256"]
print(entry["version"], len(inputs), "inputs")
PY
"${dev[@]}" -v "$PWD/runs/restore-halfcheetah/isolated/reports:/work/reports:ro" \
  -e PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src dev \
  .venv-kinetix/bin/python -m reference.official_bridge_policy \
  reports/modal/transfer-halfcheetah-001/bench --level l/mjc_half_cheetah --all \
  --out runs/restore-halfcheetah/replay
source_curve=reports/official/results/transfer-halfcheetah-001/native-curve.json
target=runs/restore-halfcheetah/replay
cmp "$source_curve" "$target/native-curve.json"
for path in "$target"/*/native.npz; do
  cmp "$path" "reports/official/results/transfer-halfcheetah-001/${path#"$target"/}"
done
LC_ALL=C shasum -a 256 "$target/native-curve.json"
