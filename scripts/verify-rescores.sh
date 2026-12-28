#!/bin/bash
# Run inside the two-core CPU container. Reuse only the files in each GPU receipt.
set -euo pipefail
out=${1:?new directory for fresh evaluations}
mkdir "$out"
for name in native-{wheel,arm,nablapo,ppo,shac}-001; do
  gamebench evaluate --runtime original --run "reports/modal/$name" --out "$out/$name"
  for result in original.json mujoco_cpu.json; do
    cmp "reports/modal/$name/task/$result" "$out/$name/task/$result"
  done
  if [[ -f "reports/modal/$name/task/curve/native-curve.json" ]]; then
    cmp "reports/modal/$name/task/curve/native-curve.json" "$out/$name/task/curve/native-curve.json"
  fi
done
