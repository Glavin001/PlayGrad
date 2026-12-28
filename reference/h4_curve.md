# Frozen H4 learning curves

Use the locked original Kinetix interpreter in the two-core Linux service.
Pass the task directory containing the checkpoints and a separate output
directory. The replay requires no GPU, learner, MuJoCo or training environment.

```sh
docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev \
  env PYTHONPATH=/work:/work/upstream/Kinetix .venv-kinetix/bin/python \
  reference/h4_curve.py reports/modal/h4-ppo-001/task runs/h4-ppo-curve

docker compose -f compose.yaml -f scripts/procedural.compose.yaml run --rm dev \
  python -m pytest -q tests/test_h4_curve.py
```

The evaluator requires an initial exported actor, checkpoints at intervals of
32 updates and a final actor. It checks the final update against `resume.json`
when present, falling back to `config.json`. Missing stages stop the run.
Every actor uses its own frozen running mean, variance and SiLU network via
`playgrad.inference.load`. Each decision uses the original world's current
green polygon minus blue circle position and velocity. The clipped actor
output is rescaled to [0, 1] and applied to the first thrust binding.
All other inputs are zero.

For every stage, the original Kinetix runtime steps 65 independent states
in parallel with automatic reset disabled. The development panel matches
`reference/validate.py` in order, with the unchanged canonical scene and
32 evenly spaced horizontal gaps from 0.55 to 1.55. A separate panel uses
`np.random.default_rng(732255).uniform(.55, 1.55, 32)`. It is an extra
evaluation panel. Keep blind final evaluation separate from model selection.

- `native-curve.json` records checkpoint hashes and both panels in each
  `stages` entry. Rows distinguish goals, hazards and timeouts. Score sums
  native shaped rewards through the first terminal decision. Effort sums
  squared thrust strength. The `thrust` field sums unmodified strength.
  Average values weight episodes equally, including failures and timeouts.
- `original.json` contains the 33 initial and 33 final development rows
  in the format used by `scripts.phase2.native`. No original task file changes.
