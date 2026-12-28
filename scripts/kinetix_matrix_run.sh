#!/bin/bash
# Run inside the bounded Linux dev service. Both processes share the cgroup.
set -euo pipefail
run_reference() {
    env PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python "$@"
}
run_reference reference/kinetix_matrix.py runs/kinetix-matrix/native
python scripts/kinetix_matrix.py
if [[ "${1:-}" == "--long" ]]; then
    run_reference reference/kinetix_matrix_long.py runs/kinetix-long &
    native_pid=$!
    python scripts/kinetix_matrix_port.py runs/kinetix-long
    python scripts/kinetix_matrix_validate.py
    wait "$native_pid"
    python scripts/kinetix_matrix_long.py
fi
