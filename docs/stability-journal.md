# Training stability journal

Question: why does NablaPO lose policies that already solved a Kinetix game? Experimental ablations are defined in
[arms.py](../playgrad/stability/arms.py). The pinned upstream library is never edited. Hypotheses, ablations and the
freeze point were fixed before any training run.

## 2026-12-28. Setup and CPU findings. No GPU run yet

### Demonstrated on CPU

**The regression sees different observations from the policy.** NablaPO stores the action-target observations in
bfloat16 and normalizes them after that rounding. A feature that never changes has zero variance, so its rounding error
is divided by sqrt(1e-8). Most Kinetix `symbolic_flat` features never change within one scene. Measured with random
actions, the CPU level model and exact batch statistics of the same rollouts:

| Scene | Constant features | L2 of the true normalized input | L2 of the rounding perturbation |
|---|---|---|---|
| Cartpole | 644 of 679 | 5.6 | 46.7 |
| HalfCheetah | 630 of 679 | 6.6 | 43.6 |
| Walker | 630 of 679 | 6.4 | 31.5 |
| Hopper | 651 of 679 | 4.8 | 30.2 |

In a six-update CPU run of the real learner (`s/h4_thrust_aim`, closed-form free step, 16 worlds of 4 steps), the RMS gap
between the action taken and the regression's action for the same observation reached 0.055 to 0.076 by updates 3 to 5.
The policy's own change per update was 0.006 to 0.026 there. With fp32 storage the gap is exactly zero. This shows the
mismatch exists. It does **not** show that it causes the loss of solved policies. The `fp32-targets` arm tests that.

**Constant features do not explain transfer failures.** Under the same action sequences they are identical in original
Kinetix and in the PlayGrad level model on all four scenes above. Negative result.

### From reading upstream

- The EMA actor receives the newest normalizer, not an average. `sync-ema` averages both with one decay.
- The normalizer is an exact running count, so its drift per update shrinks roughly as 1/update.
- The logged `grad_norm` is the regression loss when action targets are enabled. The observer records it under that name.

### Instrumentation

- Every update: outcomes, critic fit and residuals, saturation, weight steps, normalizer drift, regression gap.
- Every 20 updates: both actors saved, a canonical native episode plus 31 with action noise, predicted against realized
  return, and the action gradient split into reward and critic parts.
- Every 610 updates: complete learner state, including optimizer, simulator, buffer and random key, for replay.
- Saving every tensor at every update was rejected as too large. Bit-exact replay from a snapshot is not yet tested.
- The observer leaves training bit-identical to unmodified upstream on CPU (`tests/test_stability.py`). GPU not tested.
- The batched Kinetix scorer matches `official_bridge_policy.py` in event, steps and score on two checkpoints.

### Not available in this environment

- W&B: no credential, so no historical checkpoints were restored and nothing is backed up there.
- The earlier Modal ledger and per-app billing. The roughly $8.10 prior spend is carried over from the handoff notes.

### Planned first GPU study

Cartpole, 4,880 updates (20M transitions). The learning-rate schedule keeps its released length, so this is a prefix of
the released run. Pilot: `upstream` seed 0 twice, plus `--plain`, for GPU reproducibility, observer effect and unit cost.
Then every arm with seeds 0 to 2. Primary outcome, per run: the fraction of checkpoints after the first solve that still
solve the canonical episode in original Kinetix, for the EMA actor. Three seeds can show large effects only.

## 2026-12-28. GPU pilot, Cartpole seed 0, 4,880 updates

- **Deterministic.** `upstream` with and without the observer end in bit-identical actors, critics and optimizers.
  Results on this image are exactly repeatable, and the observer has no effect on them.
- **Upstream seed 0 never wins.** 0 of 244 checkpoints solve the canonical episode, in NablaEngine or in original
  Kinetix. It mostly times out until about update 2,400, then ends in the hazard at every later EMA checkpoint. The
  earlier project run reported a win at 1,220 and a loss at 2,440. That win did not reproduce here, for a reason not
  yet known.
- **Probe error found and fixed.** `regression_gap` read exactly 0 on GPU. XLA deletes the bfloat16 round trip inside
  the probe's own program. It now uses `reduce_precision`. The `regression_gap` column of commit `42cedfb` is invalid.
- **The training buffer really is rounded on GPU.** In the update 1,220 snapshot no value has bits below bfloat16.
- **The gap grows.** On the observations of each saved live actor's own noiseless Kinetix episode, the RMS difference
  between the raw outputs for exact and rounded observations is 0.08 at update 20, 0.22 at 1,200, 1.1 at 2,400 and 2.0
  at 4,860. The released action-target step is 0.1 RMS and shrinks over training. After clipping to the action box the
  gap is 0.04 to 0.20.

**Outcome measures, amended after `upstream` seed 0 and before any other arm was inspected.** Retention after the first
win is undefined for runs that never win. Per run, for the EMA actor's noiseless episode in original Kinetix:
1. fraction of all checkpoints that reach the goal (primary),
2. whether any checkpoint does, and the fraction of later checkpoints that still do,
3. fraction that end in the hazard over the last half of training.

## 2026-12-28. First lead: full-precision observations in the regression, one seed

`fp32-targets` seed 0 was cut by the time limit at update 4,520 of 4,880. In NablaEngine its EMA actor wins the
canonical episode at most checkpoints after about update 440. `upstream` seed 0 wins at none. Raw actions of the
`upstream` run saturate (about 80% of samples late in training). Those of `fp32-targets` do not (1 to 2%).
This is one seed, the `fp32-targets` actors are not yet scored in original Kinetix, and retention is not perfect.
Among the committed scripts, `scripts/precision_audit.py` compares gradient precision and
`reports/dense/saturation/check.py` reproduces the rounded regression input. None isolates this rounding.

## Protocol of the Cartpole study, fixed before launch

- `upstream` and `fp32-targets`: seeds 0 to 5. The other six arms: seeds 0 to 2. All 4,880 updates, observed.
- Seed 0 of `fp32-targets` suggested the hypothesis. Its test uses seeds 1 to 5 only, paired by seed with `upstream`.
- Primary measure as amended above: fraction of saved EMA checkpoints whose noiseless episode reaches the goal in
  original Kinetix. Three seeds per arm can only screen. They cannot establish a small effect.
- `upstream` seed 0 is repeated in another container to check that runs reproduce between machines.

## Protocol of the next two steps, fixed before launch

- **Full length, Cartpole.** 24,414 updates, the released length. `upstream` seeds 2 and 4, its two best short runs,
  against `fp32-targets` seeds 1 and 2. Question: does `fp32-targets` keep its win to the end?
- **Other scenes, screen.** `upstream` and `fp32-targets`, seed 0, 9,760 updates on Walker, HalfCheetah and Hopper.
  One seed per cell supports no comparison. A scene goes on to three new seeds if either arm wins the canonical
  episode at 5% or more of its checkpoints. Otherwise it is recorded as unsolved at this length.

## Spend ledger

| Date | Item | USD |
|---|---|---|
| before 2026-12-28 | Prior PlayGrad work, estimate from handoff, unreconciled | 8.10 |
| 2026-12-28 | Modal image build, CPU | about 0.01 |
| 2026-12-28 | Pilot attempt 1, no GPU visible to JAX, nothing trained, 90 s | about 0.03 |
| 2026-12-28 | Pilot attempt 2, one L4 for 16.6 min | about 0.31 |

The owner authorized 20 USD of further Modal spend on 2026-12-28, counted from the image build row.
