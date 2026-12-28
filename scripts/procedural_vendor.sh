#!/bin/bash
# Reproduce the MIT-licensed Kinetix generation subset without training / viewer imports.
set -euo pipefail
root=upstream/Kinetix
src=$root/kinetix
dest=playgrad/procedural/vendor
test "$(git -C "$root" rev-parse HEAD)" = 80ee9c292837c825cafaf9889323fdcc212efd1b
test -z "$(git -C "$root" status --porcelain)"
mkdir -p "$dest"
touch "$dest/__init__.py"
vendor() {
    local target="$1"
    {
        echo '# Kinetix 80ee9c2, MIT. See notices/Kinetix.txt and notices/procedural.md.'
        sed -e 's/from kinetix.environment.ued\./from ./g' -e 's/from kinetix.environment\./from ./g' \
            -e 's/from kinetix.util.saving import expand_env_state, load_evaluation_levels/from .padding import expand_env_state/' \
            -e 's/[[:space:]]*$//'
    } >"$dest/$target.py"
}
for name in util mutators locomotion_distribution ued_state; do
    vendor "$name" <"$src/environment/ued/$name.py"
done
vendor env_state <"$src/environment/env_state.py"
sed -n '1,29p;131,$p' "$src/environment/utils.py" | vendor utils
sed -n '1,18p;96,257p' "$src/environment/ued/distributions.py" | vendor distributions
sed -n '12d;1,153p' "$src/environment/ued/ued.py" | vendor ued
{
    echo 'import jax'
    echo 'import jax.numpy as jnp'
    echo 'from jax2d.engine import get_empty_collision_manifolds, calculate_collision_matrix'
    echo 'from .env_state import EnvState, StaticEnvParams'
    echo
    sed -n '90,182p' "$src/util/saving.py"
} | vendor padding
