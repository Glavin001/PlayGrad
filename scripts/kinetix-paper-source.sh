#!/bin/bash
# Run in the development container. Keep the historical source separate.
set -euo pipefail
read -r repo commit < locks/kinetix-paper.txt
target=upstream/Kinetix-paper
if [[ ! -e "$target" ]]; then
  git clone --single-branch --depth 1 --branch v0.1.0 "https://github.com/$repo.git" "$target"
fi
[[ "$(git -C "$target" rev-parse HEAD)" == "$commit" ]]
[[ "$(git -C "$target" rev-parse 'v0.1.0^{commit}')" == "$commit" ]]
[[ -z "$(git -C "$target" status --porcelain)" ]]
echo "Verified Kinetix v0.1.0 $commit"
# The tag points at mutable jaxued/main. Pin the last upstream commit
# that predates the Kinetix tag's commit time. No recorded paper SHA exists.
jaxued=upstream/jaxued-paper
pin=62d155ae772aa2a0ecac9541d498df7ae88e6def
if [[ ! -e "$jaxued" ]]; then
  git clone https://github.com/DramaCow/jaxued.git "$jaxued"
fi
[[ -z "$(git -C "$jaxued" status --porcelain)" ]]
git -C "$jaxued" checkout -q --detach "$pin"
[[ "$(git -C "$jaxued" rev-parse HEAD)" == "$pin" ]]
echo "Verified historical jaxued $pin"
