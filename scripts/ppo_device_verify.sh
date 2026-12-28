#!/usr/bin/env bash
set -euo pipefail
package=runs/ppo-device
if ! test -e "$package/flatbuffers-25.12.19-py2.py3-none-any.whl"; then
    python scripts/ppo_device_deps.py "$package"
fi
PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python reference/ppo_device_export.py "$package"
digest=$(sha256sum "$package/actor.json" | cut -c1-64)
python scripts/ppo_device.py "$package" --sha256 "$digest" --out "$package/cpu"
PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python reference/ppo_device_check.py "$package/cpu"
