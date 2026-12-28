#!/bin/bash
set -euo pipefail
case "$1" in
  aim|aim2d) worker=player; source=Player-1 ;;
  thrust) worker=kinetix; source=Kinetix ;;
  *) exit 2 ;;
esac
PYTHONPATH=/work:/work/upstream/$source ".venv-$worker/bin/python" reference/validate.py "$2"
