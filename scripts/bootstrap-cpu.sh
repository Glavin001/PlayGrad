#!/bin/bash
set -euo pipefail
bash scripts/sources.sh
bash scripts/engine-release-source.sh
bash scripts/kinetix-paper-source.sh
for role in core player kinetix; do
    venv=.venv-$role
    if [[ $role == core ]]; then venv=.venv; fi
    lock=locks/$role-linux-$(uname -m).txt
    if [[ ! -x $venv/bin/python ]]; then uv venv --allow-existing --python /usr/local/bin/python "$venv"; fi
    if [[ ! -f $lock ]]; then
        uv pip compile --python "$venv/bin/python" --generate-hashes "locks/$role.in" -o "$lock" >/dev/null
    fi
    uv pip sync --python "$venv/bin/python" --require-hashes "$lock"
    uv pip check --python "$venv/bin/python"
    if [[ $role == player ]]; then
        "$venv/bin/python" -m playwright install chromium --only-shell
    fi
done
python -c 'from playgrad.files import inventory; inventory()'
