#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH=/work:/work/upstream/Kinetix
python scripts/kinetix_sfl_fetch.py
for size in s m l; do
    for agent in sfl-paper sfl-1m-envs; do
        root="runs/kinetix-sfl/$agent"
        if [ ! -e "$root/$size.txt" ]; then
            date -u
            echo "Evaluating $agent ($size)"
            .venv-kinetix/bin/python -u upstream/Kinetix/examples/example_pretrained.py \
                --checkpoint_dir "$root" --size "$size" --num_attempts 20 | tee "$root/$size.tmp"
            mv "$root/$size.tmp" "$root/$size.txt"
        fi
    done
done
