#!/bin/bash
# A private Python environment in its own Docker volume. CPU dependency resolution
# is bounded by the Kinetix release commit date for packages without pins.
set -euo pipefail
cd /work
bash scripts/kinetix-paper-source.sh
venv=/paper/venv
lock=locks/paper-linux-$(uname -m).txt
if [[ ! -x $venv/bin/python ]]; then uv venv --python /usr/local/bin/python "$venv"; fi
if [[ ! -f $lock ]]; then
  /usr/local/bin/python - <<'PY'
import pathlib, tomllib
deps = set()
for repo in ['Kinetix-paper', 'jaxued-paper']:
    p = pathlib.Path('upstream') / repo / 'pyproject.toml'
    for d in tomllib.loads(p.read_text())['project']['dependencies']:
        if d.startswith('jaxued @') or d in ('black', 'pre-commit'):
            continue
        deps.add(d.replace('jax[cuda12_pip]', 'jax'))
pathlib.Path('locks/paper.in').write_text(''.join(d+'\n' for d in sorted(deps)))
PY
  tag_date=$(git -C upstream/Kinetix-paper log -1 --format=%cI)
  uv pip compile --exclude-newer "$tag_date" --generate-hashes --python "$venv/bin/python" locks/paper.in -o "$lock" >/dev/null
fi
uv pip sync --python "$venv/bin/python" --require-hashes "$lock"
uv pip check --python "$venv/bin/python"
export PYTHONPATH=/work/upstream/Kinetix-paper:/work/upstream/jaxued-paper/src
"$venv/bin/python" -c 'import jax,jax2d,jaxued,kinetix,numpy; print(jax.__version__,numpy.__version__,jaxued.__file__,kinetix.__file__)'
