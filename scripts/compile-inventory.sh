#!/bin/bash
# Local Linux builds only. Each level gets a fresh process and its own metadata.
set -euo pipefail
mkdir -p runs/cache-families
cp runs/cache-candidate/libdk_{g1,rays_jax}_sm_89_*.so runs/cache-families/
function inventory_queue {
  docker compose run --rm -T dev python scripts/compile_inventory.py --out runs/compiled-models.json
}
list=$(inventory_queue)
while IFS= read -r level; do
  [[ -n "$level" ]] || continue
  if ! bash scripts/compile-families.sh "$level"; then
    echo "Build failed for $level" >&2
  fi
done <<< "$list"
remaining=$(inventory_queue)
if [[ -n "$remaining" ]]; then
  printf 'Missing models\n%s\n' "$remaining" >&2
  exit 1
fi
