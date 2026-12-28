#!/usr/bin/env bash
# Run inside the capped Linux service. Completed size/checkpoint pairs are resumable.
set -euo pipefail
bash scripts/kinetix_sfl_run.sh
python scripts/kinetix_sfl_report.py --original-only
if [[ "${1:-}" != "--original-only" ]]; then
    bash scripts/kinetix_sfl_port.sh
    python scripts/kinetix_sfl_report.py
fi
