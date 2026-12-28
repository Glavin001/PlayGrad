#!/usr/bin/env bash
# Independent per-level CPU checks, no resume, optimizer, credentials or network.
# Run inside the bootstrapped dev container after scripts/families_pack.py.
set -euo pipefail
if [[ $# -eq 0 ]]; then
  echo 'Pass one or more explicit size/name entries.' >&2
  exit 2
fi
failed=0
for level in "$@"; do
  [[ "$level" =~ ^[sml]/[a-z0-9_]+$ && -f "runs/families/$level/manifest.json" ]] || exit 2
  if [[ -f "reports/windows/$level/windows.json" ]]; then
    echo "Existing evidence for $level. Use a new checkout for independent regeneration." >&2
    exit 2
  fi
  if ! timeout --kill-after=5 450 python -m scripts.windows "runs/families/$level" --out "reports/windows/$level"; then
    echo "Failed local reference for $level" >&2
    failed=1
  fi
done
exit "$failed"
