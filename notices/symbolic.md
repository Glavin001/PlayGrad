# Kinetix observations

[Original license](Kinetix.txt)

The pinned Kinetix flat, padded flat and entity forward functions are extracted by `scripts/symbolic_vendor.py`. The imports, type hints and named tuple container are adapted for the local JAX runtime. The renderer reads pose and velocity arrays, source constants and a contact graph. It does not call a reference simulator. Graph membership and role selection are discrete. Differentiating a coordinate feature does not differentiate the threshold for a collision.

```python
import jax
from playgrad.runtime import level
from playgrad.observations import make_observer, observed_step, observe_state
sim = level("kinetix/s/h4_thrust_aim")
render = jax.jit(make_observer(sim, "symbolic_entity"))
state, mask = observed_step(sim, sim.reset(), 9)
entities = observe_state(render, state, mask)
batch = jax.jit(jax.vmap(make_observer(sim)))
```

For reset use `initial_contacts(sim)`. After a decision use the last substep's mask, including overlaps with impulse filtering. The accumulated contact log serves a different purpose. Rollouts use MuJoCo on CPU, so a changed trajectory or contact can change an observation. The recorded-device comparison holds poses and masks fixed. It checks 11 entity fields before and after 1,248 decisions across four scenes. All 13 fields (two flat outputs and the 11 entity fields) are checked at reset for every named scene, including dimensions, dtype and a 1e-5 absolute tolerance.

Run from the repository root after bootstrap. The first command builds fresh references in the independent environment. The second requires separately generated fixtures and device recordings.

```bash
docker compose run --rm dev bash -c 'PYTHONPATH=/work/upstream/Kinetix:/work .venv-kinetix/bin/python reference/symbolic.py runs/symbolic.npz'
docker compose run --rm dev python scripts/symbolic.py
```
