#!/bin/bash
set -euo pipefail
mkdir -p upstream
while read -r repo sha; do
  path=upstream/${repo##*/}
  if ! test -d "$path/.git"; then
    git init -q "$path"
    git -C "$path" remote add origin "https://github.com/$repo.git"
  fi
  if ! git -C "$path" rev-parse --verify HEAD >/dev/null 2>&1; then
    git -C "$path" fetch --depth=1 origin "$sha"
    git -C "$path" checkout --detach "$sha"
  fi
  test "$(git -C "$path" rev-parse HEAD)" = "$sha"
  test -z "$(git -C "$path" status --porcelain)"
  echo "Verified $repo $sha"
done < "${1:-locks/sources.txt}"
