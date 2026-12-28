#!/bin/bash
# The public control simulator is a separate release from the current renderer.
set -euo pipefail
target=upstream/NablaEngine-bench
rev=8050a65daa71fbbcfe84b1b74d85443c2db960fa
if [[ ! -e "$target" ]]; then
  git clone --single-branch --depth 1 --branch v1.0.5 https://github.com/sailab-ai/NablaEngine.git "$target"
fi
[[ "$(git -C "$target" rev-parse HEAD)" == "$rev" ]]
[[ "$(git -C "$target" rev-parse 'v1.0.5^{commit}')" == "$rev" ]]
[[ -z "$(git -C "$target" status --porcelain)" ]]
echo "Verified NablaEngine v1.0.5 $rev"
