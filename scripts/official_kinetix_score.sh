#!/usr/bin/env bash
# One whole checkpoint and size. Invoke in a fresh CPU-only development container.
set -euo pipefail
agent=${1:?sfl-paper or sfl-1m-envs}
size=${2:?s, m or l}
folder=${3:?fresh result directory}
case "$agent" in sfl-paper|sfl-1m-envs) ;; *) exit 2 ;; esac
case "$size" in s|m|l) ;; *) exit 2 ;; esac
mkdir -p "$(dirname "$folder")"
mkdir "$folder"
export PYTHONPATH=/work:/work/upstream/Kinetix
export JAX_PLATFORMS=cpu WANDB_MODE=disabled
start=$SECONDS
exit_code=0
timeout --kill-after=5s 540s .venv-kinetix/bin/python -u scripts/official_kinetix_random.py score \
  "$agent" "$size" "$folder/result.json" || exit_code=$?
wall=$((SECONDS-start))
read -r peak </sys/fs/cgroup/memory.peak
read -r limit </sys/fs/cgroup/memory.max
read -r quota period </sys/fs/cgroup/cpu.max
printf '{"agent":"%s","size":"%s","exit_code":%d,"wall_s":%d,"memory_peak_bytes":%s,"memory_limit_bytes":%s,"cpu_quota_us":%s,"cpu_period_us":%s}\n' \
  "$agent" "$size" "$exit_code" "$wall" "$peak" "$limit" "$quota" "$period" | tee "$folder/resources.json"
exit "$exit_code"
