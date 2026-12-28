#!/bin/bash
set -euo pipefail
gamebench verify --phase local --out reports/phase1
gamebench bundle --phase local --out "$1"
gamebench plan --phase gpu --check integration-smoke --backend modal --gpu L4 \
  --bundle "$1" --max-calls 1 --max-run-seconds 600 --max-gpu-seconds 600 \
  --out reports/phase2-plan.json --dry-run
