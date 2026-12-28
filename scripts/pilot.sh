#!/bin/bash
# Explicit CPU-only reproduction. Each session creates a fresh directory.
set -euo pipefail
base=${1:-runs/pilot}
gamebench train --task player1/base_3d_aim --seed 90 --out "$base/aim"
gamebench train --task kinetix/s/h4_thrust_aim --seed 90 --out "$base/thrust"
gamebench train --task player1/base_2d_ui_crafting --seed 90 --out "$base/craft"
gamebench evaluate --run "$base/aim" --runtime original
gamebench evaluate --run "$base/thrust" --runtime original
gamebench train --task player1/base_2d_aim --seed 90 --out "$base/aim2d"
gamebench evaluate --run "$base/aim2d" --runtime original
