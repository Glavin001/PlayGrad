# Procedural Kinetix

The files in `playgrad/procedural/vendor` are adapted from
[FLAIROx/Kinetix at 80ee9c2](https://github.com/FLAIROx/Kinetix/tree/80ee9c292837c825cafaf9889323fdcc212efd1b/kinetix/environment/ued),
copyright 2024 Michael Matthews, under the [MIT license](Kinetix.txt).
Run `bash scripts/procedural_vendor.sh` against the clean pinned checkout to
reproduce the subset. It changes imports to package-relative paths, extracts
the padding, permutation, size and empty-world helpers, and omits UI, evaluation,
training and environment wrappers. The proposal logic, local masks, biases,
retries, overlap ranking, mutation weights and upstream permutations are preserved.

## Use in the Linux dev service

Run the following commands from the project root after bootstrapping the locked environments.

```sh
docker compose run --rm dev python -m playgrad.procedural --mode random_all --count 8 --seed 17
docker compose run --rm dev python -m playgrad.procedural --mode random --size m --filter-steps 64 --count 4 --out runs/filtered
docker compose run --rm dev python -m playgrad.procedural --mode list --level s/h4_thrust_aim --size l --mutate permute gravity --out runs/mutated
docker compose run --rm dev python scripts/procedural_smoke.py
```

The generator also supports `locomotion` and `empty` (alias `dummy`).
`random_all` draws uniformly among s, m and l and pads to l. A mixed list
uses the maximum polygon, circle, joint and thruster capacities in the list.
Set `size` to force a preset. Other settings come from the selected input.
The `.permuteN` suffix on a named level uses the pinned permutation key
derived from the list position. The numeric suffix itself has no effect.
Mutations use keys folded with their zero-based operation index. Some operations
legitimately do nothing when their upstream eligibility masks are empty.
Each explicit permutation preserves the canonical ID of each source slot.
The versioned scene format describes reset conditions. Transient solver caches
and manifold impulses from reference saves are reset. After proposal generation
there is no Jax2D stepping in the PlayGrad simulation loop.

The CPU-only generator subprocess uses JAX 0.9 and Jax2D 1.0.1 in
`.venv-kinetix` for overlap ranking and mutation relaxation. It imports the
vendored subset independently of the reference checkout. Batch seeds to
amortize subprocess startup and JIT compilation. For unfiltered sampling,
each seed uses its own PRNGKey. Filtered sampling splits a root key and
draws without replacement, using the first terminal reward in the MuJoCo port
to downweight no-op wins. Contact differences can change the filtered subset.
The filter uses [the upstream sampling rule](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/kinetix/environment/ued/distributions.py).

## Curriculum

`playgrad.procedural.Curriculum` adapts the
[reference SFL ranking](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/experiments/sfl.py)
and its optional finite-episode correction. Supply an evaluator that runs the
current policy on scenes from `sample(seeds=seeds)` and returns one
`(successes, episodes)` pair per seed. The default refresh period is 50 calls
to `draw`. Half of each batch replays uniform draws with replacement from
the highest-ranked seeds. The default constructor without a candidate pool
provides uniform sampling over 32-bit seeds. Sampling uses NumPy's generator,
so the stream differs from the original distributed JAX trainer.

```python
from playgrad.procedural import Curriculum, sample
from playgrad.files import write

curriculum = Curriculum(17, candidates=64, keep=8, train_size="s")
seeds = curriculum.draw(16, evaluate)
training_scenes = sample("random", size="s", seeds=seeds)
write("runs/curriculum.json", curriculum.log)
```

Replay the logged seed lists with the same mode, size and mutation options to
hold the curriculum fixed for policy comparisons. The sampler is a standalone
API. The current optimizer does not run adaptive training on these scenes.

## Split and distribution checks

The optional `train_size` restricts fresh and replay candidates to that size's
training seed namespace. Use it whenever evaluating generalization. The default
unrestricted sampler is retained for replaying earlier runs. In
`playgrad.procedural.partition.seed_for`, each combination of size, split
and stream gets a separate prefix and 24 bits for the index. Generation,
control sampling, dynamics, rendering and network initialization have distinct
streams. The sweep keeps the blind split untouched. Its train and dev banks
are for checking ownership. No optimizer sees those samples in this test.

Run the commands below serially after bootstrap. The Docker overlay limits
the shared cgroup to two CPU cores and 4 GB. Intermediate reference records
and the paired panel go in `runs/procedural-sweep/`.

```sh
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev python scripts/procedural_sweep.py
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev python scripts/procedural_list.py
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev python scripts/procedural_controls.py
```

Each size uses 1,000 train, 1,000 dev and 10,000 held-out random resets.
The first 1,000 held-out resets each get a separate three-operation mutation
sequence, cycling through five fixed sequences that cover all 14 operations.
For each paired reset and mutation, the reference process imports Kinetix
from the pinned checkout. The production process imports the vendored subset
with the checkout absent from its import path. Both use the same portable
serializer. SHA-256 equality compares every serialized reset field in slot
order except PlayGrad's local canonical ID. It excludes solver caches.
Each proposal also goes through MuJoCo XML compilation and one six-input
decision at 0.5. Failed cases retain their seeds, stages and exceptions.
No filter or rejection sampling is applied to this panel.

The separate physical hash removes padding, inactive slots, camera parameters
and transient fields. It replaces connections with shape-content references
and sorts the resulting graph. Two coincident, identical shapes can therefore
trigger a conservative duplicate warning. The check covers the named
evaluation levels, all three sizes and partitions, and held-out mutations
against training and development. It reports every match without retries.

An independent 10,000-draw reference panel per size uses a disjoint namespace.
The categorical bins are active polygon, circle, joint, thruster and fixed
body counts, sorted nonzero joint degrees, the set of active manual motor
and thruster bindings, and the vector of counts by role. Continuous features
are gravity magnitude and the sum of green–blue center distances. The
thresholds are 0.05 for total variation and 0.05 for Kolmogorov–Smirnov
distance. Continuous summaries include minimum, 1st, 50th and 99th
percentiles and maximum. Scenes without bindings remain in all statistics.
The upstream forced revolute joint can still have its motor switched off.

## Evidence and limits

`reports/procedural.json` is a small CPU smoke check. It records every attempted
scene and error, the exact portable scene comparison against the original small
generator and independent original shape counts. A static forest check does
not exercise CUDA or guarantee support for mesh contacts. Empty debug worlds
have no degrees of freedom and receive no forest check. This probe does not
measure large-sample distribution equivalence or cover the 10,000-reset and
1,000-mutation sign-off sweeps.

Run `docker compose run --rm dev python scripts/procedural_sfl.py` to
rebuild `reports/procedural-sfl.json`. The demo evaluates four random
held-action episodes on each of eight seeds, logs rank and probabilities,
then reuses the selected buffer on the second draw.

## Online reset batches

For iterative learners, use a persistent generator session to amortize JAX
startup and compilation across calls. The context owns a single subprocess,
processes one batch at a time and shuts down on exit. Each request supplies
its own keys. Reversing the order of unfiltered keys reverses the results.
Choose a batch size that fits memory, since results are serialized per batch.

```python
from playgrad.procedural.partition import seed_for
from playgrad.procedural.session import Session

with Session() as generator:
    for start in range(0, 1024, 32):
        seeds = [seed_for("s", "train", i) for i in range(start, start + 32)]
        scenes = generator.sample(size="s", seeds=seeds)
```

## Full procedural episodes

The control panel freezes the first 128 held-out rows of each size and
regenerates them in the native worker. Each script is an open-loop six-input
continuous policy. Idle supplies zeros. Held samples a uniform control vector
once. Alternating switches between two sampled vectors every 16 decisions.
Control keys are matched by index across the port and both original panels.
All episodes end on the first native event or the 256-decision cap. Wins
require a hard goal event. Shaped returns, hazard events and timeouts are
separate fields. No policy fitting, expert selection or seed pruning occurs.

The three solver and split combinations are `port` (MuJoCo held-out),
`heldout` (native paired) and `oracle` (native independent). The JSON summaries
use labels `port`, `paired` and `independent` respectively. Compressed NumPy
files preserve reset hashes, reward sequences with zero padding after episode
end, terminal events and lengths in this order by scene, control and decision.
Seed and policy code regenerate the exact actions. Compare paired success
gaps with a 2,000-resample paired bootstrap interval. The independent
success TV is the absolute win-rate difference. The native-only counterpart
scores both reset panels with Jax2D to separate generation effects from
solver differences. A 128-scene sample can leave considerable uncertainty.
