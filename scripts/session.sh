#!/bin/bash
set -euo pipefail
python -m playgrad.train "$1" "$2" "$3"
python -m playgrad.evaluate "$3"
