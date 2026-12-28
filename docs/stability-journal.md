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

## Spend ledger

| Date | Item | USD |
|---|---|---|
| before 2026-12-28 | Prior PlayGrad work, estimate from handoff, unreconciled | 8.10 |
| 2026-12-28 | Modal image build, CPU | about 0.01 |
| 2026-12-28 | Pilot attempt 1, no GPU visible to JAX, nothing trained, 90 s | about 0.03 |

The owner authorized 20 USD of further Modal spend on 2026-12-28, counted from the image build row.
