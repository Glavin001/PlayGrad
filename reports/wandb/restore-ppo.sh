#!/bin/bash
# Use downloaded W&B training ZIPs only. Mount the recovered inputs over the local reports.
set -euo pipefail
dev=(docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T)
for job in kinetix-jax2d-prefix-001 kinetix-ppo-prefix-001; do
  dest="runs/restore-$job"
  "${dev[@]}" dev python - "$job" <<'PY'
import json, sys
from pathlib import Path
from zipfile import ZipFile
from playgrad.files import read, sha
from scripts.wandb_backup import verify_bundle

job = sys.argv[1]
batch = "jax2d-verified" if "jax2d" in job else "prefix-verified"
entry, = [r for r in read(f"reports/wandb/{batch}.json")["runs"] if r["id"] == job]
base = Path(f"runs/restore-{job}")
archive = base / "training.zip"
assert verify_bundle(archive, entry["sha256"]) == entry["files"]
dest = base / "isolated"
dest.mkdir(exist_ok=False)
with ZipFile(archive) as z:
    files = json.loads(z.read("manifest.json"))["files"]
    prefix = f"reports/modal/{job}/"
    def restore(name):
        path = prefix + name
        target = z.extract(path, dest)
        assert sha(target) == files[path]["sha256"]
        return target
    run = read(restore("update.json"))
    for item in run["checkpoints"]:
        n = item["update"]
        assert type(n) is int and n >= 0
        assert sha(restore(f"model-{n}.msgpack")) == item["params_sha256"]
        assert files[prefix + f"state-{n}.npz"]["sha256"] == item["state_sha256"]
    print(job, entry["version"], len(run["checkpoints"]), "policies")
PY
  "${dev[@]}" -v "$PWD/$dest/isolated/reports:/work/reports:ro" \
    -e PYTHONPATH=/work/upstream/Kinetix:/work -e WANDB_MODE=disabled dev \
    .venv-kinetix/bin/python -m reference.kinetix_family_score "reports/modal/$job" \
    --out "$dest/replay.json" >"$dest/replay.log" 2>&1
done
"${dev[@]}" dev python - <<'PY'
import hashlib, json
from playgrad.files import read
for job in ("kinetix-jax2d-prefix-001", "kinetix-ppo-prefix-001"):
    def outcomes(path):
        data = read(path)
        for p in data["checkpoints"]:
            del p["elapsed_seconds"]
        return data
    a = outcomes(f"runs/restore-{job}/replay.json")
    b = outcomes(f"reports/official/results/{job}/original.json")
    assert a == b
    print(job, len(a["checkpoints"]), "matched", hashlib.sha256(json.dumps(a, sort_keys=True).encode()).hexdigest())
PY
