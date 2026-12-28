#!/usr/bin/env bash
# From repository root. Use a fresh destination below runs/.
set -eu
out=${1:?provide a fresh directory in runs}
mkdir "$out"
printf 'services:\n  dev:\n    mem_limit: 3712m\n    network_mode: none\n' >"$out/memory.yaml"
start=$(date +%s)
echo "$start" > "$out/start"
job() {
    local lane=$1 agent=$2 size=$3 cores=$4 config=$5
    local label="$agent-$size" begin end code=0
    begin=$(date +%s)
    docker compose -f compose.yaml -f scripts/paper.compose.yaml -f "$config" -f "$out/memory.yaml" \
        run --rm -T dev taskset -c "$cores" bash scripts/official_kinetix_score.sh \
        "$agent" "$size" "$out/$label" > "$out/$label.log" 2>&1 || code=$?
    end=$(date +%s)
    echo "$lane $label $((begin-start)) $((end-start)) $code" >> "$out/timing"
    return "$code"
}
large=scripts/official_kinetix_large.compose.yaml
small=scripts/player_matrix.compose.yaml
job 1 sfl-paper l 6-9 "$large" &
a=$!
(
    job 2 sfl-1m-envs l 10-13 "$large"
    job 2 sfl-1m-envs s 10-11 "$small"
) &
b=$!
(
    job 3 sfl-1m-envs m 14-15 "$small"
    job 3 sfl-paper m 14-15 "$small"
    job 3 sfl-paper s 14-15 "$small"
) &
c=$!
status=0
for pid in "$a" "$b" "$c"; do
    wait "$pid" || status=1
done
cat "$out/timing"
exit "$status"
