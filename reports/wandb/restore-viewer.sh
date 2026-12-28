#!/bin/bash
# From the repository root, with the two verified v0 downloads in runs/.
# Run in fresh folders. This check cannot start a training or cloud job.
set -euo pipefail
dev=(docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T)
"${dev[@]}" dev python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
from playgrad.files import read,sha
from scripts.wandb_backup import verify_bundle
import json
dest=Path("runs/restore-viewer")
dest.mkdir()
versions={r["id"]:r for r in read("reports/wandb/verified.json")["runs"]}
for task in ("level-epochs","player-epoch"):
    key="cpu-"+task
    entry=versions[key]
    path=Path("runs")/("restore-"+key)/"training.zip"
    assert verify_bundle(path,entry["sha256"])==entry["files"]
    with ZipFile(path) as z:
        files=json.loads(z.read("manifest.json"))["files"]
        for name, meta in files.items():
            assert Path(name).is_relative_to("reports/"+task) and ".." not in Path(name).parts
            assert sha(z.extract(name,dest))==meta["sha256"]
    print(key,entry["version"],entry["files"])
PY
"${dev[@]}" -v "$PWD/runs/restore-viewer/reports:/work/reports:ro" dev python - <<'PY'
from pathlib import Path
from runpy import run_path
test=run_path("tests/test_viewer_replay.py")
assert sorted(p.name for p in Path("reports").iterdir())==["level-epochs","player-epoch"]
with test["server"]() as host:
    test["decisions"](host, Path("runs/restore-viewer"))
PY
cmp runs/restore-viewer/decisions.csv reports/viewer-inspector/decisions.csv
LC_ALL=C shasum -a 256 runs/restore-viewer/decisions.csv
