# Native Kinetix policy bridge

Use recorded physics to evaluate the original Kinetix action processors,
entity renderer, reward, event priority and termination logic. One row is a
single decision including every physics substep. The original simulator
never integrates that decision again. This is an evaluation path with
detached observations. Training classes continue to use their own path.

## Capture in the core environment

```python
import numpy as np
from playgrad.kinetix_tape import from_cpu, concatenate
from playgrad.levels import Level

level = Level("s/h4_thrust_aim")
state, previous, tapes = level.reset(), None, []
for action in (9, [0., 0., 0., 0., .4, 0.], {"multi_discrete": [0, 0, 0, 0, 1, 0]}):
    state, tape = from_cpu(level, state, action, previous=previous)
    previous = tape["active_pairs"][:, -1]
    tapes.append(tape)
    if state["terminated"] or state["truncated"]:
        break
np.savez_compressed("runs/decisions.npz", **concatenate(tapes))
```

The optional `Level.step(..., on_substep=...)` observer receives copies of
clipped q, v and the current contact list in source body IDs. Calling
`from_cpu` advances the supplied state once and returns the new state
alongside the tape.

For NablaEngine, call `from_gpu(level, state, action, q, v, pair, dist,
name=None, previous=None)` after transferring arrays to the host. Supply
the **pre-decision** batched state, input commands of shape (B, 6), clipped
post-substep q and v of shape (B, frame_skip, nv), and decoded JAX FFI
contact tables of shape (B, frame_skip, contact_slots). The pair array
contains MJCF pair IDs with −1 for padding. Only valid pairs with distance
at or below zero become active. Pass the bare level ID as `name` when the
model name differs from the pinned source ID. Supply active rows only.
Both backends require the pinned scene's slot ordering, geometry and roles.

For successive decisions, pass the prior tape's final contact matrix as
`previous` in shape (B, bodies, bodies). Reset rows use zeros. Omitting
it after the first decision marks `input_contacts_known` false. The next
observation always uses the current window's final substep contacts.
Tapes cannot restore solver caches or represent arbitrary edited scenes.

## Native evaluation in the locked interpreter

```sh
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev \
  env PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python \
  reference/kinetix_tape.py runs/decisions.npz runs/observations.npz
```

Use `reference.kinetix_tape.replay(tape)` directly in that interpreter for
repeated batches. Array names beginning with `input_obs_` and `obs_`
contain the 11 original entity fields before and after the action. A policy
acting after replay should consume only the `obs_` fields. Output also
includes the processed device command `applied`, `reward`, `event`,
`success`, `done`, `terminated`, `truncated`, `steps`, `distance` and
`last_distance`. The renderer uses the final pose while rewards and distance
use the first scoring substep, following the native environment.

## Verification

```sh
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev python scripts/check_kinetix_tape.py
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev python -m pytest -q tests/test_kinetix_tape.py tests/test_native_rules.py tests/test_levels.py
```
