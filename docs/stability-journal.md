# Training stability journal

**The summary is [findings.md](findings.md). Read that first.** This file is the full record in date order: protocols fixed before each run, results, corrections, spend. A later section can overrule an earlier one. "Withdrawn or corrected" in the findings lists where.

First question: why does NablaPO lose policies that already solved a Kinetix game? Experimental ablations are defined in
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

## 2026-12-28. Cartpole study: full-precision regression observations keep the solution

Commit `7b834ef`, 4,880 updates, 244 saved EMA checkpoints per run, one noiseless canonical episode each in original
Kinetix. Two of the 30 runs (`long-window` seeds 1 and 2) were not scored when this was written.

| Arm | Seeds | Checkpoints that win, by seed (of 244) | Runs whose last checkpoint wins |
|---|--:|---|--:|
| `upstream` | 6 | 0, 7, 136, 86, 198, 102 | 1 of 6 |
| `fp32-targets` | 6 | 221, 212, 205, 221, 207, 213 | 6 of 6 |
| `sync-ema` | 3 | 2, 8, 130 | 0 of 3 |
| `fp32-critic` | 3 | 51, 3, 1 | 0 of 3 |
| `half-step` | 3 | 6, 47, 11 | 0 of 3 |
| `frozen-norm` | 3 | 1, 1, 4 | 0 of 3 |
| `long-window` | 1 | 9 | 0 of 1 |
| `no-critic` | 3 | 0, 0, 0 | 0 of 3 |

**Demonstrated, on this scene and length**
- On the five seeds reserved for the test, `fp32-targets` wins at 87% of checkpoints and `upstream` at 43%. The
  paired difference is 0.43, 95% t interval 0.06 to 0.81. All five pairs favor `fp32-targets`, the most extreme
  outcome possible with five pairs (one-sided sign test p = 0.03).
- The hazard ends at least 59% of late episodes in five of six `upstream` runs. In `fp32-targets` it ends none.
- The change costs no measurable training time (201 to 212 s against 203 to 213 s).
- The earlier project's failure, a win followed by a permanent loss, is the usual `upstream` outcome here.
- Runs reproduce bit for bit across containers (`upstream` seed 0, all actor tensors).

**Mechanism, supported but not proven**
- `upstream` fits the actor at rounded observations, so its output there differs from its output at the real ones. This
  gap grows from about 0.06 to between 1.0 and 2.3 raw action units in every `upstream` run. The share of samples whose
  raw action lies outside the action box grows from under 6% to between 69% and 92%. With `fp32-targets` the gap is zero
  by construction and that share stays below 2%.
- `upstream` seed 4 kept its win and has the smallest gap of the six.
- These shares average six action channels and Cartpole uses one. See the bug review below for that channel alone.
- *Withdrawn.* We proposed that the clip removes the gradient beyond the box, so the policy cannot return. The recipe sets
  `clamp_grad = "ste"`, which passes the gradient through, and targets are clipped into the box.

**Negative results**
- None of the other arms fixes the collapse. Three seeds cannot exclude small effects.
- Frozen normalization at update 244 is worse. No run holds a win. This argues against normalizer drift as the cause.
- Without any critic the eight-step window never wins. Its rewards alone do not reach the goal.
- `fp32-critic` does not help, so the effect is not about precision in general.

**Limits.** One scene, one canonical reset, a fifth of the released length. NablaEngine and Kinetix disagree on some
checkpoints: `fp32-targets` wins at 155 to 208 in NablaEngine and 205 to 221 in Kinetix.

## Protocol of the next two steps, fixed before launch

- **Full length, Cartpole.** 24,414 updates, the released length. `upstream` seeds 2 and 4, its two best short runs,
  against `fp32-targets` seeds 1 and 2. Question: does `fp32-targets` keep its win to the end?
- **Other scenes, screen.** `upstream` and `fp32-targets`, seed 0, 9,760 updates on Walker, HalfCheetah and Hopper.
  One seed per cell supports no comparison. A scene goes on to three new seeds if either arm wins the canonical
  episode at 5% or more of its checkpoints. Otherwise it is recorded as unsolved at this length.

## 2026-12-28. Rounded inputs do not rescue collapsed policies

Prediction from the proposed chain: if a collapsed policy is right at the rounded observations, it should play better
when given them. It does not. Over the 22 saved policies of an earlier full-length `upstream` run, original Kinetix
gives one win with exact observations and none with rounded ones. The exact scores reproduce the earlier archive. So the claim
that the regression keeps the policy correct at the rounded inputs is wrong, or at least not sufficient. What stands is
the intervention itself: removing the rounding during training removes the collapse on Cartpole.

**Next test, fixed before launch.** `rounded-policy` keeps the bfloat16 storage and makes the policy round its own
observations, in training and in scoring, so acting and fitting see the same input. Cartpole, seeds 0 to 2, 4,880
updates. If the mismatch causes the collapse, it should win at 75% or more of checkpoints, near `fp32-targets`. If lost
precision causes it, it should collapse like `upstream`. This arm was added after the first study was seen.

## Protocol for new seeds on the other scenes, fixed before launch

All three scenes passed the 5% screen on seed 0. `upstream` and `fp32-targets`, seeds 1 to 3, on Walker, HalfCheetah and
Hopper. 4,880 updates, so that each run fits the owner's ten-minute limit on a job. Same primary measure. Seed 0 is
reported apart, because it chose the scenes. Three pairs per scene show direction and size, not significance.

## 2026-12-28. Short against complete returns, Cartpole part of the planned analysis

This is step 1 of [GOAL.md](../GOAL.md) for the one job whose recordings are in this checkout, `transfer-cartpole-001`.
Walker, HalfCheetah and Hopper need their `feedback/` and `official/results/` folders. No simulator or GPU was used.
`scripts/paired_returns.py` pairs by update and actor hash and checks that the rewards add up to the recorded score.

- **The first eight rewards say almost nothing.** At reset the eight-decision discounted return of all 22 saves lies
  between -0.005 and +0.003. Complete returns run from -0.85 to +0.73.
- **They rank the loss wrongly in original Kinetix.** From update 1,220 (goal) to 2,440 (hazard) the short return rises
  from -0.00005 to +0.00067 while the complete return falls from +0.68 to -0.65. In NablaEngine both fall.
- Over the 19 pairs of losing saves the two rankings agree in 9 and disagree in 4 (NablaEngine), and agree in 8 and
  disagree in 7 (Kinetix). The rest tie on the short return.
- So near the reset the learner's signal about winning comes from the critic's bootstrap. This matches `no-critic`,
  which never wins. A ranking disagreement does not explain the sign of a policy update.

## Where the new plan and this study meet

| GOAL.md | State |
|---|---|
| 1. Explain losses with existing evidence | Cartpole done above. Three games wait for recordings |
| 2. Capture the missing updates without changing training | Done. Observed and plain runs are bit-identical, with a save every 20 updates |
| 2. Keep the released recipe fixed | Every arm but `long-window` changes one thing. That one also cuts worlds to 128 and lengthens the critic's span. `fp32-targets` changes storage precision only |
| 3. Independent seeds on the four priority games | Cartpole done with six. The others are running with seeds 1 to 3 |
| 3. A learned Hopper win on its training engine | Seen on seed 0 with `fp32-targets`. `upstream` never wins |
| 3. Untouched starts | Not started. Every result here uses the one authored reset |

## 2026-12-28. The mismatch is the cause on Cartpole, and the fix lasts for the full schedule

**`rounded-policy` passes its prediction.** With bfloat16 storage kept and the policy rounding its own observations, it
wins at 210, 213 and 204 of 244 checkpoints (seeds 0 to 2), and at every checkpoint of the last three quarters. The bar set
before launch was 75%. `upstream` on the same seeds: 0, 7 and 136. So the loss of precision is harmless here. The harm
comes from acting on one input and fitting the actor at another.

**Full length, 24,414 updates, 1,221 checkpoints per run, original Kinetix**

| Arm | Seed | Wins | Share of wins by quarter of training | Final checkpoint |
|---|--:|--:|---|---|
| `fp32-targets` | 1 | 1,189 | 0.90, 1.00, 1.00, 1.00 | goal |
| `fp32-targets` | 2 | 1,182 | 0.87, 1.00, 1.00, 1.00 | goal |
| `upstream` | 2 | 136 | 0.45, 0, 0, 0 | hazard |
| `upstream` | 4 | 206 | 0.67, 0, 0, 0 | hazard |

These `upstream` seeds were its best two short runs. Seed 4, the only one that kept its win through update 4,880, lost it
later and never won again.

`long-window` seeds 1 and 2 are now scored: 19% and 8% of checkpoints, both ending on a hazard.

**Hopper, corrected.** `upstream` seed 1 wins Hopper at 84% of checkpoints and `fp32-targets` seed 1 at 81%. So `upstream`
can solve Hopper. Its failure on seed 0 is not general. Wait for all three new seeds before comparing the arms there.

## Protocol for unseen starts, fixed before launch

Every training run and score so far uses the one authored reset. `reference/stability_score.py --starts` takes the last
saved EMA policy of a run, plays 1 to 16 random commands from that reset, then hands over to the policy without noise,
in original Kinetix. 256 starts per scene, the same for every policy. Starts that end during the random commands are
dropped, for all policies alike. Report goals per run. Compare arms by seed, on Cartpole seeds 1 to 5 and on the other
scenes seeds 1 to 3. Some starts may be unwinnable, so only differences between arms carry meaning. This tests small
departures from one layout. It does not test new layouts.

## 2026-12-28. New seeds on Hopper, Walker and HalfCheetah

Commit `a32e80b`, 4,880 updates, EMA policy, noiseless canonical episode in original Kinetix, wins out of 244
checkpoints. Seeds 1 to 3, fixed before launch.

| Scene | `upstream` | `fp32-targets` | Mean difference | Last 61 checkpoints, `upstream` | Last 61, `fp32-targets` |
|---|---|---|--:|---|---|
| Hopper | 204, 0, 178 | 198, 207, 205 | +0.31 | 61, 0, 61 | 61, 61, 61 |
| Walker | 165, 199, 171 | 230, 206, 197 | +0.13 | 58, 53, 49 | 61, 61, 60 |
| HalfCheetah | 204, 160, 203 | 227, 231, 237 | +0.17 | 61, 50, 59 | 61, 61, 61 |

- `fp32-targets` is ahead in eight of nine pairs. The exception is Hopper seed 1, by six checkpoints.
- With `fp32-targets` every run on every scene solves the game and holds it: 548 of 549 checkpoints in the last quarter
  against 452 of 549.
- The permanent collapse is a Cartpole result. Elsewhere `upstream` flickers (Walker, HalfCheetah) or, on Hopper seeds 0
  and 2, never finds a win.
- Three seeds per scene. The differences are consistent in direction. Their sizes are uncertain.
- These learned Hopper wins are the first on record in this project, for both arms.

## 2026-12-28. Unseen starts

Last saved EMA policy of each run, handed control after 1 to 16 random commands, original Kinetix, no noise. Goals out of
256 starts, 251 on HalfCheetah, where five end during the random commands.

| Scene | Seeds | `upstream` | `fp32-targets` | Share of starts won |
|---|---|---|---|---|
| Cartpole | 1 to 5 | 0, 0, 1, 54, 4 | 200, 204, 203, 202, 202 | 5% against 79% |
| Hopper | 1 to 3 | 246, 0, 241 | 255, 254, 253 | 63% against 99% |
| Walker | 1 to 3 | 255, 164, 188 | 250, 254, 255 | 79% against 99% |
| HalfCheetah | 1 to 3 | 233, 198, 216 | 249, 245, 243 | 86% against 98% |

- `fp32-targets` is ahead in 13 of 14 pairs. The exception is Walker seed 1, 250 against 255.
- `rounded-policy` on Cartpole, seeds 0 to 2: 198, 201, 204, like `fp32-targets`.
- At full length on Cartpole, `fp32-targets` seeds 1 and 2 win 177 and 204, `upstream` seeds 2 and 4 win none. Seed 1 won 200
  at update 4,860, so longer training made it somewhat less robust.
- About a fifth of the Cartpole starts defeat every policy tested. Some may be unwinnable.
- These starts are small departures from one layout. They say nothing about new layouts or other scenes.

## Conclusion so far

NablaPO 0.1.1 acts on exact observations and fits the actor to bfloat16 copies. On these four Kinetix scenes that storage
costs success and stability. On Cartpole, the only scene with the `rounded-policy` control, the mismatch is the cause. Storing the copies in float32, a
change of two lines, removes it at no measured cost in time. Open: how the mismatch turns into a collapse, whether it
matters on tasks with few constant observations such as DMC and Brax, and how the repaired learner compares with PPO
and SHAC.

## 2026-12-28. Why Cartpole deteriorates and HalfCheetah does not

Evidence recorded during the existing runs, plus one CPU experiment. No new training. Independently reviewed, and corrected below.

**Order of events.** Gap: RMS difference between the action taken and the action the regression sees for the same state.

| | Cartpole `upstream`, 6 seeds | HalfCheetah `upstream`, 3 seeds |
|---|---|---|
| Gap passes 0.1 | update 480 to 1,120 | never |
| Last winning checkpoint | update 620 to 4,740, one seed never wins | the last one saved |

Medians over 20 updates. Single updates on HalfCheetah reach 0.12 to 0.20. The gap warns early: Cartpole seeds 2 to 5 keep
winning for 1,800 updates or more after it passes 0.1.

The first version of this table also compared saturation over all six action channels. That was unfair, because Cartpole ignores
five of them and HalfCheetah two. On the channels each scene uses, live policy, training noise, four episodes per
checkpoint in original Kinetix (`upstream`, Cartpole seeds 1 to 5, HalfCheetah seeds 1 to 3):

| Used channels only | Update 1,000 | Update 2,000 | Update 4,000 |
|---|---|---|---|
| Cartpole, gap | 0.04 to 0.28 | 0.25 to 1.33 | 0.54 to 1.53 |
| Cartpole, share beyond the limit | 0.01 to 0.35 | 0.16 to 0.69 | 0.58 to 0.94 |
| Cartpole, episodes won | 0.00 to 1.00 | 0.00 to 1.00 | 0 on every seed |
| HalfCheetah, gap | 0.03 to 0.04 | 0.03 | 0.03 |
| HalfCheetah, share beyond the limit | 0.07 to 0.12 | 0.17 to 0.20 | 0.21 to 0.29 |
| HalfCheetah, episodes won | 0.50 to 1.00 | 1.00 | 0.75 to 1.00 |

With `fp32-targets` the share at update 4,000 is 0.03 to 0.22 on Cartpole and 0.07 to 0.08 on HalfCheetah.

**The mismatch moves a policy that has nothing to learn.** `scripts/mismatch_drift.py` repeats the released regression on
754 recorded Cartpole states, with the policy's own clipped action as the target. There is no reward, critic or physics.

| Start: `transfer-cartpole-001`, update 1,220 | Beyond the limit after 1, 10, 30, 100 updates | Gap after 1 and 100 |
|---|---|---|
| Exact for both | 0.10, 0.01, 0.00, 0.00 | 0, 0 |
| Rounded copies for the regression, as released | 0.42, 0.53, 0.59, 0.65 | 0.58, 0.76 |
| Rounded for both | 0.05, 0.01, 0.00, 0.00 | 0, 0 |

On the one channel Cartpole uses, two seeds: 0.35 beyond the limit at the start, 0.64 and 0.65 after 100 updates with the
mismatch, 0.00 with exact inputs. The table above covers all six channels.

Adding random target steps of the released size gives the same picture. From update 4,880 saturation goes to 0.81 with the
mismatch and to 0.02 or less without, on two seeds. The untrained policy does not saturate in any arm: its normalizer has unit
scale and amplifies nothing. The control is not motionless. Actions beyond the limit are pulled back to it, and Adam takes full steps
on small gradients, so only saturation and gap separate the arms, not total movement.

**The critic is not misled at the collapse.** Its bias over noisy live episodes has a median within 0.01 of zero on every
`upstream` run, and its mean prediction follows returns down to about -0.87. On all runs the action gradient is almost
entirely the critic's: 32 to 600 times the reward part on Cartpole, 12 to 15 times on HalfCheetah. No gradient row was
ever non-finite.

**Which failures are training failures.** All collapsed Cartpole runs fail in both simulators. In the last quarter,
`fp32-targets` wins 58 to 61 of 61 checkpoints in NablaEngine and 61 of 61 in Kinetix. HalfCheetah `upstream` seed 2 is
a transfer gap: 61 of 61 in NablaEngine and 50 of 61 in Kinetix.

**Noise levels differ between the two scorers.** The Kinetix column "Noisy goal" uses action noise 0.05. The NablaEngine
record uses the training noise, 0.2. Do not compare them. At 0.2 the repaired Cartpole policies win only 36% to 70% of
NablaEngine episodes, so they are stable without noise and not robust to large noise.

## 2026-12-28. Where the mismatch comes from

Three things have to meet. Two are in the released NablaPO 0.1.1 and one is in our inputs.

1. **NablaPO rounds the regression copies.** `core/windows.py:194` and `core/targets.py:16` store them in bfloat16, while
   the rollout uses float32. It is hard-coded, has no setting, and no comment, document or changelog entry gives a reason.
   Saving memory on long observation histories is a guess. In our runs it saves about 6 MB.
2. **The benchmark recipe divides by almost nothing.** It sets `norm_eps = 1e-8`, so an input that never changes is
   divided by 0.0001. The library default is `1e-5`, a divisor of about 0.003. We use the recipe unchanged.
3. **Kinetix's flat observation is mostly constant.** On 754 recorded Cartpole states, 35 of 679 inputs vary and 644 do
   not. 532 of those are zero, which rounds exactly. Of the other 112, 48 change when rounded, for example 5.2 to 5.1875.
   After division that is a median shift of 4.5 and more than the clip of 10 for the largest.

NablaPO's own benchmark tasks use each original task's observation vector. An independent review measured four DeepMind
Control tasks under random actions: Cartpole swing-up, Cheetah run, Hopper hop and Walker run have 5 to 24 inputs and none
is constant. So they do not meet condition 3. No training comparison was run there, and Brax was not measured.

**World size is not the cause.** The review was asked whether our scenes are too small. Rounding error is relative, so size
cancels for inputs that vary. Recomputed here on the recorded Cartpole states, error after normalization (L2):

| All inputs multiplied by | 1/16 | 1 | 10 | 16 |
|---|--:|--:|--:|--:|
| From the 644 constant inputs | 24.2 | 46.7 | 57.0 | 62.4 |
| From the 35 varying inputs | 0.13 | 0.13 | 0.14 | 0.13 |

**What remains open.** The review finds nearly the same input error on HalfCheetah (43.6) as on Cartpole (46.7), from
random-action rollouts. The action gap still differs, so input error alone does not predict which game collapses. The
review also corrects one reading above: in real training the amplification starts after the first update, not later.

## 2026-12-28. Independent bug review

A reviewer without our conclusions checked the arms, observer, scorer, unseen-start test, training task and tables.

- **Nothing invalidates the main result.** Compiled programs contain the intended change for `fp32-targets`,
  `rounded-policy`, `fp32-critic`, `no-critic` and `frozen-norm`. The scorer equals NablaPO's actor. Unseen starts match 32
  sequential replays. No bug was found by reading the task's rewards, resets, terminals and timeouts. Every recomputed table matched.
- **Corrected above.** Saturation over unused channels, the withdrawn chain, `long-window`, and a conclusion that was too broad.
- **Repaired Cartpole is stable, not robust.** With training noise 0.2, `fp32-targets` ends at 57% to 74% of training
  episodes won. Before collapsing, `upstream` reached 20-save averages of 0.66 to 0.83 at that noise on seeds 2 to 5, against
  peaks of 0.48 to 0.74 for `fp32-targets`. These are selected peaks. HalfCheetah has no such weakness: 99%.
- **The other arms were tested with the fault present.** They show that nothing else rescued the faulty learner. They do not
  show that normalizer drift, step size, window length or critic precision are harmless in the repaired one.
- **Not covered.** The GPU runs themselves, and the unseen-start table, whose raw files stay on the Modal volume. We compared
  that table with those files again and it matches.

The observer now records saturation and gap per channel.

## 2026-12-28. Why the collapse is permanent, and what still separates the games

CPU only. Live policies at updates 1,000, 2,000 and 4,000 on their own Kinetix states with training noise, used channels only.
Cartpole seeds 1 to 5, HalfCheetah seeds 1 to 3. Code in `scripts/gap`.

- **Constant inputs cause the gap in both games.** Rounding only the constant inputs reproduces the whole gap. Rounding only the
  varying ones gives 0.003 to 0.08.
- **HalfCheetah learned to cancel the shift.** Its `upstream` gap is 0.03. Policies trained without rounding would have a
  gap of 1.7 to 3.4 on the same kind of input. Cartpole's grows from 0.04-0.28 to 0.54-1.53.
- **Training cannot see the damage on Cartpole.** Share of actions beyond the limit, `upstream`, update 4,000:

| | Real action | Action the regression sees |
|---|---|---|
| Cartpole, seeds 1 to 5 | 0.94, 0.90, 0.93, 0.58, 0.85 | 0.09, 0.01, 0.09, 0.12, 0.20 |
| HalfCheetah, seeds 1 to 3 | 0.21, 0.29, 0.22 | 0.14, 0.19, 0.17 |

  Targets are clipped into the box, which pulls an escaped action back only if the regression sees it outside. On Cartpole it
  mostly does not. This replaces the withdrawn chain. It explains why the policy stays lost, not what starts the escape.
- **A hypothesis that failed.** We expected the regression alone to widen the gap on Cartpole and close it on HalfCheetah.
  Starting from healthy `fp32-targets` policies with nothing to learn, the Cartpole gap falls from 5.63 and 1.32 to 0.03
  within 100 updates, and the HalfCheetah gap from 1.65 to 0.32 and 0.62. Two seeds each, the rest cut by the time limit. So the
  difference needs the full loop of game, critic and learning signal.
- **A pattern in four games, not a finding.** Cartpole uses one control and collapses. Hopper uses three and fails on two of
  four seeds. Walker and HalfCheetah use four and flicker. The target step is normalized over all six channels, so one live
  channel gets about twice the step of four. `half-step` did not rescue Cartpole, so step size alone is not the answer.

**Literature**
- The [NablaPO paper](https://arxiv.org/html/2611.39503v1) does not mention bfloat16 or observation rounding in the parts we read
  (all but the end of the appendix). It reports a late collapse that smaller steps prevented, and critic runaway with short windows.
- On its humanoid tasks, about 1,600 inputs, 4,096 worlds and 64 steps, float32 copies would take about 1.7 GB against 0.85. Those configurations do not
  use the running normalizer that amplifies the error here. Memory is our guess at the reason.
- [Qi et al. 2025](https://arxiv.org/abs/2510.26788) report the same kind of fault in language-model RL: bfloat16 rounding makes the acting
  and trained policies differ, and removing the difference stabilizes training. [Later work](https://arxiv.org/html/2602.01826v1) disputes that
  precision is the whole cause there.
- [Moalla et al. 2024](https://arxiv.org/abs/2405.00662) describe irrecoverable PPO collapse linked to growing pre-activations. Related in outcome, not the same mechanism.

## When does the rounding matter?

It needs all three: rounded copies (hard-coded for every task), a running normalizer on the actor's input
(`learner.actor.input_norm`, or `input_ema`), and inputs that never change but do not survive rounding. Released configurations:

| | Actor input scaling | Exposed? |
|---|---|---|
| `configs/bench` (DMC, Brax, and our Kinetix runs) | Divides by measured spread, at least 0.0001 with `norm_eps = 1e-8` | If inputs never change |
| Humanoid tasks | Fixed hand-set factors such as 0.2. `input_norm` and `input_ema` are off | No, from reading the code |

`python -m scripts.input_check FILE.npz` measures it from recorded observations. Random-action states, error relative to signal:
DMC Cartpole, Cheetah, Hopper and Walker 0.002 to 0.003. Kinetix Cartpole, Hopper, Walker and HalfCheetah 4.8 to 8.4, and still 1.4 to 3.0 with
`norm_eps = 1e-5`. Training was unharmed at the first level and harmed at the second. Nothing between them was tested, so there is
no measured threshold. The ratio warns of exposure and does not rank damage: HalfCheetah has a higher ratio than Hopper and suffers less.

## The check now runs before every training run

`playgrad/inputs.py` runs when `playgrad/transfer.py` builds a task, and saves its result in the run record under `task.inputs`. It moves
the saved start state at random, finds the inputs that never change, and compares their rounding error with the signal. It
warns above 0.01 if the learner in use really rounds its copies. It needs no physics step and gives the
same error as recorded play on Cartpole (46.7) and HalfCheetah (43.6). `strict=True` raises an error instead. We use a warning for now, because
the original learner is still our labelled baseline. The older training paths outside `playgrad/transfer.py` are not covered.

**All 74 authored levels are exposed.** `reference/input_levels.py`, original Kinetix, eight random episodes of up to 128 decisions per level.
The error is 4.8 to 27 times the signal, median 11. Hopper, Walker and HalfCheetah are among the six least exposed. Cartpole is 19th. This is exposure when training on one level,
not proof of harm: only four levels were trained. Short random play can miss inputs that change later. Table: [input-exposure.csv](input-exposure.csv).

## Where should the fix live: the learner or the task?

**Recommendation: the learner.** The Kinetix observations are valid. They repeat facts that do not change, which is redundant and not wrong.
The learner acts on one version of the input and fits another. That is a learner fault, so no task should have to work around it.

| Option | Changes the task? | Evidence |
|---|---|---|
| Full-precision copies (`fp32-targets`, general form `full-precision`) | No | Trained on four games, up to six seeds on Cartpole |
| Centered inputs (`centered-inputs`), each input minus its first value | An adapter, no information lost | On all 74 levels the error falls from 4.8 to 27 times the signal to at most 0.009. Never trained on a GPU |

`full-precision` also keeps goals, which the humanoid tasks have and Kinetix does not. It has passed only a short CPU plumbing run on Kinetix. No humanoid
was trained. The extra memory, computed from the released recipes at 2 bytes per stored value, is about 0.4 GB for LAFAN1 tracking and
0.5 GB for the joystick.

`python -m playgrad.train_any` is NablaPO's own command for any task family, with the check always on and `--full-precision` as an option.
The check reads the actor settings that the trainer will use. All six released humanoid recipes that we tested do not divide by measured spread, so rounding
can move an input by at most 1/256 of itself. A humanoid recipe that turns that scaling on is measured like any other task. Tested with
the real recipes and a toy environment, because the robot model is not installed here. A task that cannot be read gives a warning, never a pass.

### When is a task change legitimate?

1. The trained policy is scored in the original, unmodified Kinetix.
2. The change follows one rule for every game, with nothing tuned per game.
3. It adds no information that the original policy could not see, and does not change physics, rewards, goals, hazards or starts.
4. Every method in a comparison gets the same change, PPO included.
5. The unchanged task is reported next to it.

A change that breaks rule 3 makes a new task. It can be worth building, but it gets its own name and its results are not Kinetix results.

## Protocol of the PPO comparison, fixed before launch

Question: how much training does each combination need before it wins the original game and keeps winning?

| | Simulator | Learner | Runs |
|---|---|---|---|
| B | Jax2D | Kinetix's released single-level PPO | new, 153 updates |
| C | NablaEngine | the same PPO | new, up to 600 updates |
| D | NablaEngine | NablaPO, `fp32-targets` | existing, 4,880 updates |

- Games Cartpole and HalfCheetah. Seeds 1, 2 and 3 for every method, because seed 0 was the screening seed. One L4 each.
- 153 PPO updates and 4,880 NablaPO updates are both 20 million decisions. C runs longer to compare equal training seconds.
- PPO keeps the released optimizer, its 131,072 decisions per update and its 81,920-update schedule, in the `matched` profile: the same observations,
  controls and reward as NablaPO. Neither learner is tuned here. Both see only the canonical start in training.
- Scoring in original Kinetix with the code NablaPO was scored with: the policy mean without noise, 16 attempts at 0.05 action noise, and
  the last policy on the 256 unseen starts. PPO is also scored with its own sampled actions, so its exploration is not hidden or penalized.
- **First win:** the first saved policy that wins without noise. **Sustained win:** the first saved policy from which at least 90% of the
  saves in the next 4 million decisions win. Runs that never do so are reported as such, not dropped.
- PPO saves every update up to 16 and then every fourth, 0.13 to 0.52 million decisions. NablaPO saves every 0.08 million. A first win can
  therefore look later for PPO by up to one interval.
- Seconds are the learner's update calls only, without compilation, saving or scoring. NablaPO's recorded runs also computed diagnostics, so one plain run
  per game measures its speed.
- Three seeds show large differences only. Prefixes of long schedules say nothing about final performance after the full schedule.
- Path A of the roadmap, NablaPO on DeepMind Control or Brax, uses other games and is not in this table.
- Expected cost about 2 USD. One pilot runs first.
- After the pilots, before any comparison was computed: training and scoring moved to separate containers, because the Jax2D pilot's scoring hit the
  ten-minute limit. The runs, their lengths and the measures did not change.

## 2026-12-28. PPO comparison: results

Sustained win in original Kinetix, seeds 1, 2, 3, as decisions in millions and learner seconds on one L4. Per run: [ppo-comparison.json](ppo-comparison.json).

| Game | Combination | Decisions (M) | Seconds | Median | Wins on unseen starts at 20M decisions |
|---|---|---|---|---|---|
| Cartpole | Jax2D + PPO | 4.2, 8.9, 6.3 | 46, 97, 69 | 6.3M, 69 s | 204, 140, 190 of 256 |
| | NablaEngine + PPO | 9.4, 37.2, 2.1 | 18, 78, 4 | 9.4M, 18 s | see below |
| | NablaEngine + NablaPO, full precision | 2.6, 3.5, 1.9 | 14, 19, 10 | 2.6M, 14 s | 200, 204, 203 |
| HalfCheetah | Jax2D + PPO | never, 5.2, 3.7 | never, 58, 40 | 5.2M, 58 s | 6, 246, 248 of 251 |
| | NablaEngine + PPO | 5.8, 6.8, 4.7 | 17, 19, 13 | 5.8M, 17 s | see below |
| | NablaEngine + NablaPO, full precision | 1.4, 0.6, 0.5 | 13, 6, 5 | 0.6M, 5 s | 249, 245, 243 |

NablaEngine + PPO was scored on unseen starts only after its full 79M decisions: 191, 0, 198 on Cartpole and 249, 233, 247 on HalfCheetah.
"Never" means not within the 20M decisions of that run. It won at its very last save.

- **NablaPO needs fewer decisions than PPO.** On medians 2.4 to 3.6 times fewer on Cartpole and 9 to 10 times fewer on HalfCheetah. On HalfCheetah every
  NablaPO seed beats every PPO seed. On Cartpole one PPO seed in NablaEngine (2.1M) is inside NablaPO's range.
- **In seconds the learner matters less.** With NablaEngine, NablaPO against PPO is 14 s against 18 s on Cartpole, too close to call with three seeds, and
  5 s against 17 s on HalfCheetah.
- **NablaEngine supplies most of the time saved on Cartpole.** The same PPO is 3.5 to 3.8 times faster to a sustained win than in Jax2D by median seconds, although it needs as many or more decisions.
- Together, NablaEngine + NablaPO reach a sustained win 4.8 times (Cartpole) and 10 times (HalfCheetah) sooner than Kinetix's own PPO in Jax2D.
- **PPO also loses Cartpole.** Seed 2 with NablaEngine won from 37M decisions, then fell from 99.9% to 12% success in its own training simulator between
  updates 556 and 560, and did not return by 79M. Its unseen-start score is 0. Seed 3 dipped twice and recovered. In NablaPO's two full-length runs with full precision
  (100M decisions) nothing comparable happened. Seeds differ and are few, so this is not a measured difference in stability.
- Playing PPO's sampled actions instead of its mean gives the same picture.

Limits. Three seeds, two games. NablaPO's precision fix was found on Cartpole and checked on all four games, while nobody adjusted PPO, whose
released recipe is meant for billions of decisions. Seconds exclude compilation: about 15 s for PPO in NablaEngine and 50 to 74 s in Jax2D. NablaPO's
run had 22 to 34 s of set-up and saving outside its logged time. When that is included, short runs are dominated by start-up.
NablaPO's time per update comes from one plain run per game. The networks differ (253,069 parameters for PPO's actor and critic).

## Protocol for Walker and Hopper, fixed before launch

The PPO comparison protocol above, unchanged: seeds 1 to 3, 153 updates for Jax2D + PPO, 600 for NablaEngine + PPO, the recorded `fp32-targets` runs for
NablaPO, one plain speed run per game, the same commit (6f64392), scoring and definitions. No recipe is adjusted for either game.

Expected from the earlier seed-0 pairs, scored with sampled actions: Walker solved by PPO in Jax2D within 34M decisions, first in NablaEngine at 50M. Hopper
unsolved by PPO in both, up to 34M and 100M. If PPO does not solve a game here, the result is "not within this budget", not "cannot".
Worst case 3.9 USD in 20 containers, each under ten minutes. The scoring of NablaEngine runs is split, since it came close to the limit last time.

## Protocol: is NablaPO's fixed action noise a weakness? Fixed before launch

Question from the owner: NablaPO trains with fixed 0.2 action noise, PPO learns its noise. Are NablaPO's policies more fragile, or are the games hard at that noise?
No training. Policies of seeds 1 to 3 at about 20M decisions (NablaPO update 4,860, PPO update 152, both 19.9M): NablaPO with full precision, PPO + NablaEngine, PPO + Jax2D.
Original Kinetix, canonical start, action noise 0, 0.05, 0.1, 0.2 and 0.4, 1,000 attempts per level. Cartpole again in NablaEngine.
PPO plays its average action. Both methods' actions are limited to [-1, 1] before the noise is added, and attempt i meets the same nudges for every
policy. A policy that does not win without noise is left out and listed.

**Decision rule** (the owner's). Per game, measure how many points a method's win rate falls from its own noiseless result, averaged over its policies.
Main comparison: NablaPO against PPO + NablaEngine at 0.2, original Kinetix.

- NablaPO falls at least 20 points more on two or more games: more fragile, recommend step 2.
- Both fall about equally: the game is hard at that noise, recommend keeping 0.2.
- NablaPO holds up as well or better: not a weakness, recommend stopping.
- Anything else, or too few policies: inconclusive, and say what is missing.

Details the rule left open, fixed here and in `scripts/noise_report.py`: a game counts with at least two eligible policies per method, and two games are
needed. "About equally" means within 20 points. If most counted games are about equal and both methods lose at least 20 points there, the outcome is
"hard games". If they lose less, it is "not a weakness". NablaPO more fragile on exactly one game is inconclusive.

Known beforehand: PPO never won Hopper, so Hopper cannot count, and PPO + NablaEngine seed 2 first won Cartpole at 37M. A CPU rehearsal of the
script with 24 attempts on one Cartpole pair (seed 1) was seen before this was written: at 0.2, 15 of 24 for NablaPO and 24 of 24 for PPO.
Limits: this tests fragility, not whether other noise would make NablaPO learn faster. Three seeds only show large differences. NablaPO's policies have met
0.2 noise in training, PPO's their own learned level, which is recorded.
Worst case 0.88 USD: five containers with a 480 s deadline.

## 2026-12-28. Walker and Hopper: results

Same definitions as the PPO comparison above. Seeds 1, 2, 3. Per run, all four games: [ppo-comparison.json](ppo-comparison.json).

| Game | Combination | Decisions to a sustained win (M) | Seconds | Median | Wins on unseen starts, last policy, of 256 |
|---|---|---|---|---|---|
| Walker | Jax2D + PPO | 11.5, not shown, 8.9 | 128, not shown, 98 | 11.5M, 128 s | 252, 252, 255 |
| | NablaEngine + PPO | 21.5, 16.3, 21.5 | 63, 47, 59 | 21.5M, 59 s | 245, 255, 252 (after 79M) |
| | NablaEngine + NablaPO, full precision | 1.0, 3.0, 3.7 | 10, 30, 36 | 3.0M, 30 s | 250, 254, 255 |
| Hopper | Jax2D + PPO | never won | | | 0, 0, 0 |
| | NablaEngine + PPO | never won | | | 0, 0, 0 (after 79M) |
| | NablaEngine + NablaPO, full precision | 3.7, 3.0, 3.0 | 27, 22, 22 | 3.0M, 22 s | 255, 254, 253 |

- **Hopper is the clearest result of the four games.** No saved PPO policy of six runs wins once, in 20M decisions with Jax2D or 79M with NablaEngine, by average
  or sampled actions. All three NablaPO runs win for good by 3.7M. This means "not within this budget", not "cannot": PPO's released schedule is far longer.
- Playable recording of all nine Hopper policies in original Kinetix: [replay/hopper.html](replay/hopper.html). NablaPO reaches the goal in 88 to 96 steps (3 s), PPO runs out of time.
- **Walker:** PPO solves it, NablaPO needs 3.8 to 7 times fewer decisions and 2 to 4.3 times less learner time on medians.
  "Not shown": Jax2D seed 2 first won at 16.3M, too late in a 20M run to cover the 4M window.
- PPO first won Walker in NablaEngine at 12M to 19M here, against 50M in the earlier seed-0 run.
- With the original learner, Hopper seed 2 never won and ends at 0 of 256.
- Hopper Jax2D seed 1 was moved to another machine by Modal at update 40 and failed on its half-written folder. It was repeated from the start with identical training code
  (commit 22fa22e).

## 2026-12-28. Is NablaPO's fixed action noise a weakness? Result: inconclusive by the rule

**Corrected 2026-12-29.** The protocol limited every command to [-1, 1] before the noise. Training does not, so full commands were weakened by the noise in this test only. Cartpole repeated with the limit
after the noise as in training, 200 attempts per policy: NablaPO 68.5 at 0.2 and 5.8 at 0.4, PPO of both simulators **100 and 100**. The PPO numbers at 0.4 below are therefore too low, and the conclusion on Cartpole
stands and is stronger. The other three games were not repeated.

Original Kinetix, percent of 1,000 attempts won, mean over the policies that win without noise. Per policy: [noise-test.json](noise-test.json).

| Game | Method | Policies | 0.05 | 0.1 | **0.2** | 0.4 |
|---|---|---|---|---|---|---|
| Cartpole | NablaPO | 3 | 100 | 100 | **69.5** | 8.0 |
| | PPO + NablaEngine | 2 | 100 | 100 | **100** | 95.3 |
| | PPO + Jax2D | 3 | 100 | 100 | **100** | 78.3 |
| HalfCheetah | NablaPO | 3 | 100 | 99.9 | **99.6** | 88.9 |
| | PPO + NablaEngine | 3 | 100 | 100 | **99.9** | 99.8 |
| | PPO + Jax2D | 2 | 100 | 100 | **100** | 100 |
| Walker | NablaPO | 3 | 99.8 | 99.8 | **99.8** | 97.3 |
| | PPO + NablaEngine | 1 | 99.3 | 99.5 | **98.8** | 98.7 |
| | PPO + Jax2D | 3 | 99.9 | 99.8 | **99.8** | 98.0 |
| Hopper | NablaPO | 3 | 100 | 100 | **99.9** | 87.2 |
| | PPO, both simulators | 0 | | | | |

Cartpole again in NablaEngine, at 0.2: NablaPO 56.3, PPO + NablaEngine 95.4, PPO + Jax2D 76.2.
Left out, no win without noise at 20M: PPO + NablaEngine on Cartpole seed 2, Walker seeds 1 and 3, Hopper seeds 1 to 3. PPO + Jax2D on HalfCheetah seed 1, Hopper seeds 1 to 3.
Walker seed 3 narrowly misses without noise and wins 85% at 0.2, but the rule leaves it out.

- **By the rule:** more fragile on one game (Cartpole, 30.5 points against 0), about equal on one (HalfCheetah, 0.4 against 0.1), too few policies on two. Two games were
  needed, so the outcome is inconclusive. Missing: PPO + NablaEngine policies that win Walker and Hopper at 20M decisions.
- **More PPO policies could not turn this into "more fragile".** NablaPO loses 0.2 points on Walker and 0.1 on Hopper, so it cannot lose 20 points more than PPO there.
  This is arithmetic on the results, noticed afterwards and not part of the rule.
- **The Cartpole weakness is real** in both simulators and on every seed pair, and larger at 0.4.
- Hypothesis, not tested: PPO's learned noise is much larger than 0.2. On the channels each game uses, its standard deviation is 0.74 to 0.95 on Cartpole and 0.73 to 1.3 on
  HalfCheetah and Walker in NablaEngine, before the game limits the action. Its policies were trained under far rougher conditions, which would make them sturdier.

**Decision (owner, 2026-12-28): keep the fixed 0.2 action noise and skip step 2.** No noise schedule or learned noise will be tested. The Cartpole weakness at 0.2 and above
stays a known limit of the NablaPO policies. Reopen this if a game that matters needs policies that tolerate more noise.

## Protocol: can every level be won, and is the port right? Fixed before launch

`reference/level_check.py`, all 74 levels, no training, L4.

- **Possible:** a search over saved game states looks for commands that reach the goal. A level counts only if those commands, played from the authored start, end
  in the game's own goal event. A failed search is not proof that a level is impossible. That needs an argument, as for `l/h16_thruster_goal`,
  whose thrusters give at most 7.44 against gravity 9.81 in the original file (`reference/large_reach.py`).
- **Port:** the same 100 fixed command scripts play in original Kinetix and in NablaEngine 1.0.5, the engine used for training. The earlier panel used MuJoCo on CPU
  as a stand-in. Compared per level: wins (gate as before: within 5 points), outcomes per script, and positions. Contacts are solved differently, so paths are expected to separate after impacts.
- Levels are not edited. One that cannot be won is excluded from training comparisons.
- CPU rehearsal on four levels reproduced the earlier original-Kinetix script wins exactly (0, 0, 13, 18) and won all four by search.

### Results

`docs/level-check.json` has every number and the winning commands. `scripts/level_check_report.py` makes it.

**The table below is partly wrong. See the correction that follows this section.**

**Possible: 66 of the 74 authored levels have a verified win in original Kinetix.** That includes 19 of the 27 levels that nothing had won before.

| Level | Verdict for the authored file | Why |
|---|---|---|
| `l/h8_maze_2`, `l/h11_obstacle_avoidance`, `l/h16_thruster_goal` | Impossible | The thrusters lift with 4.8, 3.5 and 5.3 against gravity 9.8. The player falls, and even its best path lands on the deadly floor at least 0.65 units from any wall, platform or goal (`reference/heavy_levels.py`) |
| `l/h12_platformer_1`, `l/h13_platformer_2` | Almost certainly impossible | Lift 5.0 against 9.8. It can brush the side of the first platform 0.4 units below its top, but not get up. No win in 6 x 4,096 searches in either simulator |
| `l/hard_beam_balance` | Almost certainly impossible | A slow seesaw must throw a ball up to a goal 1.5 units above it. Estimated top of a throw: 0.4 units or more too low |
| `l/hard_cartpole_wheels` | Almost certainly impossible | The goal is at height 4.6. The car standing on end with the pole up reaches about 2.7, and nothing on it pushes upward |
| `l/hard_cartpole_thrust` | Open. Won in NablaEngine, not in the original | In NablaEngine the cart hits the wall, tips upright, and its thruster (5.0 N against a weight of 4.7 N) flies it to the goal. No win in the original in 6 x 4,096 and 6 x 16,384 searches |

- These come from the authored files, not from the port. Both simulators agree on them, and the lift is computed from the JSON alone.
- The five falling players are saved with a density of 1.6 to 2.1. `l/h7_maze_1`, the same maze idea with density 1.0, can be won. With density 1.0 (an edited copy, for diagnosis only),
  all of them except `l/h11_obstacle_avoidance` were won on the first search. Why the authors saved the higher density is unknown.
- **Decision for this study: these levels are left out of training comparisons and reported as left out.** The levels are not edited.

**Port: right in rules and motion, close but not identical in contacts.** Panel in NablaEngine 1.0.5 on 40 of 74 levels:

- 38 of 40 are within 5 points of original wins. The other two win more often in NablaEngine: `m/h11_thrust_left_easy` 19 against 12, `s/h0_weak_thrust` 18 against 12.
  All 40 together: 248 wins against 240 of 4,000. The same script ends the same way (goal, hazard or time) in 96.1% of the cases. Lowest: `l/car_launch`, 81%.
- The five falling levels, which touch nothing before the floor, end with bodies at most 0.009 units apart. Levels that rest on contacts from the start are 0.03 to 0.07 apart after five decisions.
- The other 34 levels have no NablaEngine panel. Their earlier evidence is the MuJoCo-on-CPU panel: 69 of 74 levels within 5 points.
- `l/hard_cartpole_thrust` is the only level, of those searched in both, that was won in one simulator and not in the other, and a failed search does not make it impossible. A win list from one simulator does not transfer to the other on unstable levels, because small differences grow.

Deviations: the first two launches compiled engine code on GPU machines, and a CPU compile job was packed too full, so 27 of its 50 levels hit the deadline. That wasted about 1.5 USD
and is why 34 levels have no NablaEngine panel. 21 large levels were searched on the local CPU with 256 particles instead. Not planned beforehand: the density diagnosis and `--climb`.

Which levels have training results to compare: `docs/level-status.md` (4 of the 66).

## Correction, 2026-12-28: the Kinetix files changed after the paper, and two of my verdicts were wrong

The paper trained PPO from scratch on every level (Appendix I, Figures 16 to 18). It won all eight levels that the search here did not. I had not checked that before
calling seven of them impossible or almost certainly impossible. Its plots are vector graphics, so the numbers behind them are now in `docs/paper-ppo.json`
(`scripts/paper_curves.py`): mean solve rate of five seeds every 5.24M decisions up to 100M.

| Level | Paper's PPO, best | Gravity saved in Kinetix v0.1.0 | Gravity in the files used here |
|---|---|---|---|
| `l/h8_maze_2` | 100% | 0 | 9.81 |
| `l/h11_obstacle_avoidance` | 40% | 1.6 | 9.81 |
| `l/h12_platformer_1` | 80% | 1.8 | 9.81 |
| `l/h13_platformer_2` | 100% | 1.8 | 9.81 |
| `l/h16_thruster_goal` | 100% | 4.4 | 9.81 |
| `l/hard_beam_balance` | 78% | 9.81 | 9.81 |
| `l/hard_cartpole_thrust` | 100% | 9.81 | 9.81 |
| `l/hard_cartpole_wheels` | 100% | 9.81 | 9.81 |

- **Cause for five levels, a bug in Kinetix:** its level loader (`import_env_state_from_json`) never reads the saved gravity, so every level runs at 9.81. Commit
  "Kinetix v1.0.0" (5ab0595, 2025-03-22) then loaded and saved all 74 files again to fix a wall gap, which wrote 9.81 into the ten files that had less. Read and tested directly:
  the v0.1.0 file of `l/h16_thruster_goal` still loads as 9.81 with either loader. With its saved 4.4 applied, one thruster full and the other half on wins in 57 decisions, and the same
  commands crash after 29 at 9.81. The paper's PPO must have trained with the saved gravity, because `h16` cannot be won at 9.81. That last step is an inference. The authors do not say it.
  The loader had this fault from the first public commit (2024-11-06), so no public version has ever played the ten levels as designed. Until March 2025 the right values were at least in the files.
  PlayGrad copies the current files faithfully. The argument that `h8`, `h11` and `h16` cannot be won **as currently shipped** still holds.
  My density explanation was beside the point: the density is the same in both versions.
- **The other three are reported as solved in the paper.** Their files differ from the paper's only in the left wall, 5 cm further out then. I first concluded from this that they can be won
  and that my search was too weak. That is withdrawn for `l/hard_beam_balance` and `l/hard_cartpole_wheels`: see "Two levels are balancing tasks" below.
- **`l/h4_cartpole`, one of the four trained games, is also affected:** designed with gravity 2.2, played at 9.81 here and in every public Kinetix version. All comparisons in this journal used 9.81 for both methods, so they
  stand among themselves. They should not be set against the paper's Cartpole curve. The other affected levels are `h5`, `h7`, `h14` and `h17`.
- **The paper's PPO as a reference for the other three trained games** (same gravity): HalfCheetah-Hard first at 90% after 47M, Hopper-Hard at best 27% and
  Walker-Hard 0% in 100M decisions. NablaEngine + NablaPO won them reliably after 0.6M, 3.0M and 3.0M. This is not a matched comparison: the paper used a transformer, object lists
  as observation, discrete buttons and sampled evaluation over five seeds. Our own PPO baseline, with the same inputs and controls as NablaPO, did better than the paper's on Walker (11.5M).
- **What a search can show:** a found win proves that a level can be won. A search without a win proves nothing. The paper's results should have been the first check.
- Reproducing the paper's runs: it reports 7, 9 and 14 L40S hours per billion decisions for small, medium and large levels. At about 1.95 USD per hour, one large level for
  100M costs about 2.7 USD, all levels with one seed about 165 USD and with five seeds about 825 USD. The published curves are used instead. The authors publish no logs or single-level agents.

**Search with the saved gravity applied** (`level_check --files`, v0.1.0 files): all five were won on the first try: `h8` in 43 decisions, `h11` 49, `h12` 79, `h13` 65, `h16` 55.

**Replay test.** Kinetix ships no solutions or solvability tests for these levels. Its expert dataset covers random levels, and the repository has no script that writes such
trajectories. `reference/level_check.py` now finds commands and `reference/replay_wins.py` tests them against the game without a GPU, so a change to a level or the
physics can be checked. At the last full run 57 of the 66 stored command lists passed (small 10 of 10, medium 23 of 24, large 24 of 32).
The other nine depend on rounding differences in contacts. The search was stopped at the owner's request: it is not how levels are validated from here on.

## Tests that every level is what it should be, 2026-12-28

`tests/test_level_fidelity.py` with `reference/level_facts.py`, all 74 levels, CPU, about three minutes, no search or training. `.github/workflows/levels.yml` runs it on every pull request.

- **File against original:** every saved field must arrive in the running game. Each field is also changed on purpose to see that the loader notices. `gravity` is the only one it ignores.
- **Shipped files against the paper's version:** identical except gravity in ten levels and the 5 cm wall move.
- **Original against PlayGrad:** start poses and speeds, mass, inertia, roles, which bodies collide, time step and length. The motion caused by gravity, motors and thrusters is
  measured in the real Jax2D engine with its solver off, for 24 combinations of pose, speed and controls per level, and must agree within 0.02%. A green body put on each goal
  and each hazard must give the same result in both games.
- **The tests themselves:** six deliberate mistakes (gravity, mass, thruster power, thruster binding, roles, start pose) must each be caught.

Result: 74 of 74 match. Known differences are listed by name in the test, and it fails if one appears or disappears.
Not covered: contacts and joints under load, which solvers handle differently by design (see the 100-script panel above), and NablaEngine's own integration, which needs a GPU.

### Contact detail the fidelity tests do not cover

In `s/h2_one_wheel_car` the plate's end drags on the floor. In original Kinetix it lies still. In PlayGrad's CPU stand-in it rattles by about 0.01 rad, with a spin between -0.55 and
0.66 rad/s that changes within four physics steps. The wheel moves the same in both. Whether NablaEngine rattles too has not been measured. A policy that reads the spin sees this noise.
After a hard landing a box also hops by up to 2 cm in the stand-in and slides flat in the original (`m/h13_thrustfall_right`, `m/h14_thrustblock`). It then lies still in both.

Many levels start with bodies that slightly overlap. The two games push them apart differently. `reference/coast.py` leaves all 74 levels alone for 8 decisions and compares them:

- 50 levels: speeds within 0.05 units/s after the first decision.
- 24 levels: a larger gap at first, 0.05 to 1.46 units/s. In 19 of them the positions still agree within 0.021 after 8 decisions.
- The other five: `s/h9_explode_then_thrust_over` 0.35 units and 1.5 rad apart, `l/car_swing_around` 0.07 and 0.40 rad, `l/h0_angrybirds` 0.06, `l/chain_lander` 0.06, `s/h0_weak_thrust` 0.035.

`s/h9` starts with bodies deep inside each other on purpose ("explode"), so the games really differ there. PlayGrad was measured with its CPU stand-in, not with NablaEngine.

In `l/car_swing_around` this moves the goal. The goal ball starts 0.007 units inside the left wall. The original tolerates that and the ball stays put. MuJoCo pushes it out, it rolls right at 0.28 units/s, falls off its
shelf after about 140 decisions and is 4 units away at the end. NablaEngine does the same at first: in the stored panel it is 0.048 from the original after 5 decisions, exactly the stand-in's distance.

**Joint stops cost slightly different amounts of energy.** `l/h15_swing_up`, the same controller in both games: angles and energy agree within 0.6% over the first swing. Then the loose elbow hits
its 45-degree stop hard, and the original loses about 0.2 more of 6.4. It then creeps over the top instead of sweeping over it, so it needs 133 decisions instead of 107. A single push followed by
free swinging agrees within 1.6% of the energy after 145 decisions. This is not a wrong mass, motor or gravity. (Corrected later: the cause is Jax2D's position correction of joints, not the stop. See the last section.)

**Hits on loose pillars differ.** `l/h0_angrybirds`, a ball that rolls along the floor into the left pillar, 17 speeds from .8 to 4 units/s in steps of .2: the pillar falls from 3.0 upward in the original, but from
2.4 upward and also at 1.6 and 1.8 in PlayGrad's MuJoCo version. A sliding ball without spin: from 3.4 against from 2.0. After the hit the ball keeps less speed in PlayGrad (rolling at 2.4: .85 against 1.34).
So the pillars are easier to knock over there, and a policy could learn hits that fail in the original. The cause was not looked for, and NablaEngine itself was not measured. No training has used this level.

**A held pose can move the swimmer, in both games.** `l/mjc_swimmer`: a stiff motor that holds one bent pose makes the light chain vibrate, and for some poses it travels up to 3 units. Which pose does so differs
(tail and head bend 0 and .7 in PlayGrad, -1.2 and -.7 in the original). The joints overshoot their .79 stop up to 1.3 in both. So this comes with the level, not from the port, but a policy that learned to
vibrate in one game cannot be expected to transfer.

### Two levels are balancing tasks, not levels to win

`l/hard_cartpole_wheels` and `l/hard_beam_balance` have a goal that hangs out of reach. The pole's tip would need its cart 3.3 units up, and nothing pushes the cart upward.
The beam can throw its ball about 0.15 units up, and the goal is 1.4 above it.

- The paper reports 100% and 78% "solve rate". The public code counts a level as solved only when green touches the goal. The rules and these two files have not changed since
  the first public commit, and the paper's reward section says the same, so the public code does not explain those numbers.
- `images/cartpole.gif` in Kinetix shows `l/hard_cartpole_wheels`. In all 288 frames the goal stays in the same pixels and the agent only balances.
- Guess, not verified: the paper's runs gave credit for lasting until time runs out. Only the authors can confirm it. Until then their numbers on these two levels cannot be
  compared with ours.

`solutions/` therefore tests them as balancing (`BALANCE = True`, reported as `"aim": "balance"`): last all 256 decisions without touching a hazard. Both controllers do so on all 17
cases in both games. With zero commands all 17 are lost. The rules of the levels are unchanged, so training on them can still never earn the goal reward.

`l/hard_cartpole_thrust` is balanced the same way, 17 of 17 in both games. Whether it can also be won is open: one thruster can lift the cart once it stands on end, but no way
to stand it up was found in the original game.

## What the paper's PPO struggles with, 2026-12-28

Owner's direction: take the paper's PPO results as the baseline, find what PPO struggles with, and train on those levels first.
The reward pays for getting closer to the goal, plus 1 for touching it. `reference/detour.py` plays stored wins in original Kinetix and measures how far each one
first moves away from the goal ("away", in units of an arena 5 wide). Numbers: [detour.json](detour.json).

| Level | Away | Paper's PPO, best solve rate in 100M decisions |
|---|---|---|
| `s/h9_explode_then_thrust_over` | 3.36 | 0% |
| `l/hard_pinball` | 1.25 | 99% |
| `l/rail` | 0.95 | 0% |
| `l/lever_puzzle` | 0.55 | 0% |
| `l/h15_swing_up` | 0.52 | 18% |
| `l/h2_car_ramp` | 0.43 | 0% |
| `l/car_swing_around` | 0.18 | 2% |
| the other levels measured | at most 0.13 | see `level-status.md` |

- **Six of the seven levels whose win moves away by 0.15 or more are levels that PPO fails, at 18% or less.** The exception is Pinball, where the ball falls away by itself.
- The paper names `l/h2_car_ramp` as deceptive for this reason: the car must back up for a run-up and is punished for it. PPO never reached that goal in 1 billion decisions.
- The other failures are not of this kind: walking (`l/mjc_walker`, `l/mjc_walker_easy`, and partly `l/mjc_hopper`) and exact handling (`l/h6_lorry`, `l/grasp_hard`).
- To watch it: [replay/levels](replay/levels/index.html) plays every winning controller in original Kinetix, with the distance to the goal, and next to it the trained policy where there is one
  (serve the folder over HTTP; recorded by `reference/record_solutions.py`).
- Limits: a stored win is one way to win, not the shortest. Eight wins did not repeat in this program and are left out, among them all walkers and hoppers, Lorry and
  the hard Grasper. Their motion is so sensitive that rounding in a differently compiled program changes the end. This is a pattern over levels, not a proof of cause.

## Protocol: NablaEngine + NablaPO on the levels where PPO does worst. Fixed before launch

- **Question:** does it win levels that the paper's PPO wins 18% of the time or less?
- **Levels:** the worst of the paper, without `l/h5_flappy_bird`, which runs at the wrong gravity. `l/mjc_walker` (paper 0%) and `l/mjc_hopper` (27%) are done: three wins of three seeds each.
  First round, engine code already compiled: `l/h2_car_ramp`, `l/h6_lorry`, `l/car_swing_around`, `l/mjc_walker_easy`, `l/h15_swing_up`.
  Second round, if the budget allows: `s/h9_explode_then_thrust_over`, `l/rail`, `l/lever_puzzle`, `l/grasp_hard`.
- **Method:** the recipe of the PPO comparison unchanged: `fp32-targets`, 4,880 updates = 20 million decisions, the same reward, no tuning per level, no edited level.
- **Seeds:** seed 1 first. Seeds 2 and 3 only for levels that seed 1 wins. A single seed is a screen, not a result.
- **Measure:** first and sustained win in original Kinetix, as defined for the PPO comparison. The paper's PPO is a published reference with another network, observation and
  control scheme, up to 100M decisions, so this is not a matched comparison.
- **Expectation, written before the runs:** `l/mjc_walker_easy` is won. The levels with a detour are probably not, because NablaPO is given the same reward and follows it even more directly.
  No expectation for `l/h6_lorry`.
- Cost: at most 0.97 USD for round one, about 0.6 expected, plus at most 0.10 to compile four engines on CPU. Every container stops within ten minutes.

### Round one: Walker won, the four others never

Original Kinetix, 20M decisions. Each run has 244 saved policies, Walker 237 because its training was cut at 19.3M by the time limit.

| Level | Paper's PPO, best | Saved policies that win | Sustained win at |
|---|---|---|---|
| `l/mjc_walker_easy` | 12% | 211 of 237, all of the last 20 | 1.9M decisions |
| `l/h15_swing_up` | 18% | 0 of 244 | never |
| `l/car_swing_around` | 2% | 0 of 244 | never |
| `l/h2_car_ramp` | 0% | 0 of 244 | never |
| `l/h6_lorry` | 0% | 0 of 244 | never |

- The expectation held for the four levels it covered. The three levels with a detour settle early on standing as near to the goal as they get, and stay there. So does Lorry.
- **The reward does not make the detour a bad deal, it only hides it.** It pays 0.1 per unit of distance and 1 for the goal, so the detour of Car-Ramp costs 0.04 and winning earns more than 1. No saved policy wins
  in any test attempt, noisy ones included, so the learner probably never saw the goal reward. Its window is 8 decisions; the hand-written run-up and jump take 73 to 75.
  Hypothesis: this is a failure to find the win, not to learn it. Tested below with `demo-starts`, not supported.
- **Walker easy, all seeds:** sustained wins at 1.9M, 1.3M and 1.0M decisions, median 1.3M, at the first winning save each time. Every one of the last 20 saves wins, and the goal is reached in
  70 to 75 decisions. The paper's PPO reaches at most 12% in 100M. With `l/mjc_walker` and `l/mjc_hopper`, that makes three walking and hopping levels that its PPO fails and NablaPO wins with nine of nine seeds.
- **`l/h6_lorry` is almost a lottery as authored.** The goal is a strip in the deadly floor and stands out by 0.00037 units. Touching both in the same physics step is a loss, and a ball that falls
  from the lorry moves about 0.035 per step. So it wins only when a step happens to end inside that sliver: from 1.5% of tried heights in PlayGrad and 1.4% in the original. Four of 164 ball drops from
  the lorry won. No hand-written controller was found (0 of 17), and no way to lower the ball slowly. This is in Kinetix's own file, not our port. It fits the paper's 0% and ours,
  and says nothing about either learner, so the level should not count in comparisons. No other fixed goal is this flush: the next is `l/hard_lunar_lander`, 0.025 above its floor. The level is not edited.
- **Correction for `l/car_swing_around`:** in training its goal ball rolls away, in the original it lies still (see "Contact detail"). The 0 of 244 is therefore not clean evidence about the learner.
- Round two is not run. Three of its four levels have detours as large or larger, so it would mostly spend money on the same answer.

## The authors' gravity is back in ten levels, 2026-12-28

Approved by the owner. `playgrad/gravity.py` holds the ten saved values, read from the files of the paper's version. PlayGrad's scene loader applies them, and `reference/original.py` applies the same
table to original Kinetix, including the loader inside its own PPO. Kinetix's files are not edited. `tests/test_level_fidelity.py` compares both games with the paper's files.

- **What this changes:** these ten levels are now the authors' levels and no longer those of the public Kinetix. A policy for them must be compared under the same table.
- **What becomes historical:** every result in this journal on `l/h4_cartpole`, by NablaPO and by our PPO, was made at 9.81 and stays valid only for that game. Cartpole has not been trained at 2.2.
  The searches and stored wins on the ten levels were made at 9.81 too, except the five searches at the saved gravity in the correction above.
- `reference/large_reach.py` and `reference/heavy_levels.py` describe the shipped files, 9.81 included, and are kept as they were.

## Protocol: does Car-Ramp fail because the win is never found? Fixed before launch. EXPERIMENTAL

- **Question:** round one never won `l/h2_car_ramp`, and the learner probably never saw the goal reward. If training shows it the way, can it learn the level?
- **One change:** arm `demo-starts`. At each reset, half of the training episodes start at a random moment of the winning run of `solutions/l_h2_car_ramp.py`, with that moment's clock, and half at the normal start.
  Level, physics, reward, learner, precision, window, noise and number of decisions are those of round one. The learner sees states, never the controller's inputs.
- **Known method, not ours:** starting along a demonstration was used for Montezuma's Revenge (Salimans and Chen 2018) and is close to reverse curricula (Florensa 2017). Those move the start backwards in steps. Here it is
  uniform over the run, which needs no schedule and no tuning.
- **Run:** one, seed 1, 4,880 updates = 20 million decisions, at most 0.20 USD.
- **Measure:** first and sustained win in original Kinetix **from the normal start**, as in every other run.
- **Reading the result:** a sustained win supports "not found" over "cannot be learned". Single wins that do not last are only partial support. No win leaves both open: then the saved policies are
  played from later points of the run, on CPU, to see from how far back they win. One seed is a screen in every case.
- **It never counts as a win over PPO,** because the learner gets a hint from a controller that PPO did not get.
- Before launch, on CPU: only the start states differ from the normal task, evaluation starts normally, and every tenth stored start is still winnable (`tests/test_demo_starts.py`).

### Result: shown the way, it still does not learn it

One run, seed 1, all 20M decisions. Original Kinetix, from the normal start: **0 of 244 saved policies win**, best score 0.07, the same as round one.

Then, as the protocol asks, the saved policies took over from 19 points of the controller's run in original Kinetix (`reference/demo_points.py`, every fourth of 73 decisions, first to last):

| Who plays on | Wins (#), hazard (x), neither (.) | Goals with the training noise |
|---|---|---|
| No input at all | `..........xxxxx####` | 13% |
| Before training | `.............xxxx##` | 13% |
| 0.2M decisions | `.............x#####` | 25% |
| 1.0M | `.............xx####` | 21% |
| 3.9M | `.............xxxx##` | 13% |
| 10.0M | `.............x#####` | 24% |
| 19.9M | `.............x#x###` | 25% |

- **The trained policies win from only the last third of the run, where the car is about to land anyway.** That is hardly more than no input at all, which wins from the last four points. More training does not push this back towards the start.
- **"It never sees the goal" is therefore not the whole reason.** In this run some starts did reach the goal, and the learner still did not learn the part just before it, which only asks it to keep driving. The hypothesis of round one is not supported.
- **What it does not show:** why. One seed, one level, one way of choosing starts. Hypothesis, not tested: NablaPO improves its policy by following gradients through the physics. Touching the goal is a sudden
  +1 without a slope, so that reward reaches the policy only through the critic. PPO learns from the outcome itself and needs no slope. PPO on the same engine with the same starts would separate
  "NablaPO cannot use this reward" from "the level is hard to learn". Against the hypothesis: NablaPO does win nine of nine runs on walking levels with the same +1, though there the distance reward already points at the goal.

### What the critic learned about momentum, and what the policy does with it. CPU, 2026-12-29

`reference/command_values.py` holds one command for eight decisions (the learner's window) from states of the hand-written winning run in original Kinetix, and scores it as the learner does: discounted
reward plus the critic's value afterwards. Last saved policy and critic of each run, seed 1.

- **The objective is not the obstacle.** At the discount of .99 the winning run is worth .56 at the start and parking on the ramp .06. Backing up costs at most .17 of reward, and the car earns it back.
- **Normal starts:** training reached the goal 0 times. The critic scores full reverse at the start -.105 and forward +.05. Nothing tells the policy to back up.
- **`demo-starts`:** training reached the goal 17,420 times, and the critic did learn from it. During the run-up (decision 43, 3.8 units/s) it scores full drive 1.44 and the policy's own choice .12.
  The policy still commands .63. The motor is a speed servo, so .63 brakes a car that is already faster.
- **Why it does not climb there is open.** At decision 38 the score is flat (.12 to .14) for every command from -1 to .75 and .54 at 1: no slope to follow. At decision 43 there is a slope from .25 upward, and it is still not
  followed. Untested candidates: gradients through wheel contact, clipping, and the noise of .2 around the command. PPO compares outcomes and needs no slope, so PPO with the same starts would separate the cases.
- **Limits:** one seed, one level, a few states of one run, policy and critic trained in NablaEngine and judged in original Kinetix. The critic matches the logged value at the start (.057 against .058).
  A first version of this check used the wrong activation and epsilon and gave impossible values. It was discarded.

### The paper's PPO on the levels whose route leads away from the goal, with and without pretraining. 2026-12-29

Read from the vector plots of arXiv 2410.23208v2 (Figures 16 to 18 and `car_ramp.pdf`), means of five seeds. "Fine-tuned": first 5B decisions on random M levels, then 100M on the level itself.

| Level | From scratch, best / end | Fine-tuned, best / end |
|---|---|---|
| Car-Ramp | 0 / 0 | 0 / 0 |
| Lever-Puzzle | 0 / 0 | 0 / 0 |
| Rail | 0 / 0 | 0 / 0 |
| Thruster-Wait (`s/h9_explode_then_thrust_over`) | 0 / 0 | 0 / 0 |
| Car-Swing-Around | .02 / 0 | .02 / 0 |
| Swing-Up | .18 / 0 | .60 / .60 |
| Pinball (the ball falls away by itself) | .99 / .98 | 1.0 / .86 |

Car-Ramp has a second result: an agent pretrained for 5B decisions on random **L** levels (one pretraining seed) wins about 5% at once, .76 after 1M more decisions on the level and .93 after 5M. From scratch, 1B decisions give 0.
So PPO learns Car-Ramp quickly once it wins now and then. Our `demo-starts` run reached the goal in 17% of its training games and did not. The two differ in the network they start from, so this is a hint and not a comparison.

## Protocol: can PPO learn Car-Ramp from the same starts? Fixed before launch. EXPERIMENTAL

- **Question:** NablaPO did not learn `l/h2_car_ramp` although half of its training games started along the winning run. Can PPO, in the same engine, from the same starts?
- **Run:** one, seed 1, NablaEngine + Kinetix's PPO in the `matched` profile, untouched. Up to 600 updates = 79M decisions, stopped by the clock at the latest after nine minutes, at most 0.20 USD. The owner approved it.
- **Starts:** `playgrad/ppo_demo_starts.py` uses the table, the share of one half and the clock of `demo-starts`. Checked on CPU before launch (`tests/test_ppo_demo_starts.py`): the states equal the table, the observations equal
  NablaPO's, nothing else in PPO's settings or state changes, and two real updates run.
- **Measure:** the average action, played from the **normal start** in original Kinetix. First win and sustained win, at 20M decisions (NablaPO's amount) and at the end. If it does not win, the saved policies also take over from points of the
  run, as for NablaPO.
- **Reading the result.** PPO wins: these starts are enough to learn the level, and the failure belongs to NablaPO as we run it. That does **not** say which part. PPO also differs in its noise (learned, starting at 1.0, against a fixed .2), its discount
  (.995 against .99), its network and its amount of data per update. PPO does not win: the starts, or the level within this budget, are a problem for both.
- One seed is a screen. PPO gets a hint here, so nothing in this run compares with the paper's PPO.

### Result: PPO learns it from the same starts

One run, seed 1, all 79M decisions in 221 s of training. Original Kinetix, average action, **normal start**:

| | PPO | NablaPO (`demo-starts`) |
|---|---|---|
| First win | 18.4M decisions (update 140) | never in 20M |
| Afterwards | every one of the 116 later policies wins, also 16 of 16 times with noise of .05 | - |
| Decisions to the goal, last policy | 63 (the hand-written controller needs 73) | - |
| Unseen starts, last policy | 143 of 256 won, 113 end in the hazard | not measured |

Policies taking over from points of the controller's run (`reference/demo_points.py`, every fourth of 73 decisions, first to last):

| PPO after | Wins (#), hazard (x), neither (.) |
|---|---|
| 1.0M decisions | `.............xxx###` |
| 10.0M | `.............x#####` |
| 11.5M to 15.2M | `.............######` |
| 15.7M | `...################` |
| 17.8M | `..#################` |
| 18.4M | `#.#################` |
| 19.4M | `###################` |

- **The value of momentum spread backwards from the goal**, as the theory says: first the landing, then the run-up, last the backing up.
- **So these starts are enough to learn the level, and the failure of `demo-starts` belongs to NablaPO as we run it.** One seed.
- **It does not say which part of NablaPO.** Besides how the policy improves, PPO differs in noise (on the motor .8 when it broke through, against a fixed .2), discount (.995 against .99), network and data per update.
- **PPO looked just as stuck at 10M decisions** and broke through between 15M and 20M. NablaPO was stopped at 20M. Its share of won training games was flat from start to end (about 17%), while PPO's rose from 6% to 14% before the jump, so there is no
  sign that NablaPO was about to break through, but this run does not exclude it.
- Weakness: from slightly different starts PPO falls into the gap in 113 of 256 games. It learned one jump well, not the general skill.
- PPO got a hint, so this is not a result against the paper's PPO, which never wins this level from scratch.

## Protocol: is it NablaPO's settings or its way of improving the policy? Fixed before launch. EXPERIMENTAL

The owner's question: PPO learned Car-Ramp from these starts and NablaPO did not, but their settings differ too. Match the settings, so that the physics gradients are what differs.

- **Run:** one, seed 1, PPO in NablaEngine with the same starts, now with NablaPO's settings (`playgrad/ppo_matched.py`): noise fixed at .2 (was learned, from 1.0), discount .99 (.995), lambda .95 (.9), NablaPO's two networks and
  initialization (one shared layer and five of 128 each), normalized inputs (raw), and the value of the next state when time runs out (was 0). 304 updates = 40M decisions, twice NablaPO's. At most 0.16 USD, approved by the owner.
- **Not matched:** how the policy improves (likelihood ratio against physics gradients), decisions before the critic takes over (64 against 8), data per update (131,072 against 4,096), and PPO's optimizer and learning rate, which belong to its way of improving.
- **Checked before launch on CPU** (`tests/test_ppo_matched.py`): only these settings change, the starts and steps equal the first PPO run's, PPO's targets equal NablaPO's lambda-returns, and the saved policy plays as in training.
- **Measure:** first and sustained win from the normal start in original Kinetix, for the newest policy (`live`, as the first PPO run was scored) and NablaPO's running average (`ema`, as NablaPO was scored).
- **Reading.** Still wins: these settings are not the reason. The cause is then among the differences not matched. Does not win: the settings are at least part of the reason, unless they only hurt PPO. The next test would be PPO's settings in NablaPO.
  A late or unstable win lies in between and is reported as such. One seed is a screen.

### Result: with NablaPO's settings PPO does not learn it either

One run, seed 1, 40M decisions. Original Kinetix, normal start: **0 of 89 saved policies win**, newest or averaged, best score .07. The first PPO run won from 18.4M on. In training the share of won games stayed at 12 to 17% (NablaPO about 17%).

| Policies taking over along the controller's run | Wins (#), hazard (x), neither (.) |
|---|---|
| First PPO run, 19.9M | `###################` |
| PPO with NablaPO's settings, 19.9M | `..x..........######` |
| PPO with NablaPO's settings, 39.8M | `.xxxxxxxxxxxx######` |
| NablaPO, 19.9M | `.............x#x###` |

- **So the settings matter, and the physics gradients are not needed to explain NablaPO's failure here.** With these settings a method that uses no gradients through the physics gets stuck at the same place.
- **It does not clear the gradients.** NablaPO might still fail with PPO's settings. It is also possible that some of these settings only hurt PPO. One seed.
- **Which setting is open.** Six changed together: noise, discount, lambda, network, input normalization, value at the time limit.

Evidence on the noise, without training: the first PPO run's policies at its breakthrough, 32 noisy games from each of the eight points of the run-up (points 5 to 12 of 0 to 18; `reference/demo_points.py ... NOISE`).

| Policy | Games won from the run-up at noise .2 | at noise .8, what it trained with |
|---|---|---|
| 14.7M decisions | 0% at every point | 0 to 3% |
| 15.2M | 0 to 3% | 3 to 28% |
| 15.7M | 100% | 44 to 84% |

- **At the moment of the breakthrough the large noise found wins that noise of .2 almost never finds**, and half a million decisions later the policy had learned them. That makes the noise the first suspect.
- Against it as the only cause: the matched run's own policies win nothing from the run-up at noise .8 either (10.0M, 19.9M and 39.8M). A policy may have to be shaped by the noise during training, or another setting matters too.

## Protocol: does NablaPO learn Car-Ramp with larger training noise? Fixed before launch. EXPERIMENTAL

- **Why:** PPO learned the level from these starts with its own settings and failed with NablaPO's, and its large noise found wins on the run-up that noise of .2 does not find. The owner had decided to keep .2 and approved this test
  after seeing that evidence. The default of all other runs stays .2.
- **Run 1:** arm `demo-starts-noise`, seed 1, 20M decisions. One change from `demo-starts`: action noise .8 in place of .2. At most 0.20 USD.
- **Run 2, only if run 1 never wins:** NablaPO with every setting of PPO that can be matched, same starts, at most 0.20 USD. Its details are written down before its launch.
- **Measure:** as before, first and sustained win from the normal start in original Kinetix, without noise. Then the takeover points along the run.
- **Reading run 1.** Sustained win: the small noise was the obstacle, for this level and seed. Next would be other seeds, and whether noise .8 harms the levels NablaPO already wins, before any change of the default. No win: larger noise alone is not
  enough. A few wins that do not last are partial support only.
- Not a result against the paper's PPO: training gets a hint.

### Result of run 1: larger noise alone is not enough

Seed 1, all 20M decisions. Original Kinetix, normal start: **0 of 244 policies win**, averaged or newest, best score .07. The share of won training games stayed at 16 to 18% throughout.

| Policies taking over along the controller's run, last policy | Wins (#), hazard (x), neither (.) |
|---|---|
| NablaPO, noise .8 | `.............xxx###` |
| NablaPO, noise .2 | `.............x#x###` |
| PPO with NablaPO's settings | `.xxxxxxxxxxxx######` |

- **The noise is not the obstacle by itself for NablaPO.** Its policy does not even learn the last six points, which PPO learns with either set of settings. So NablaPO has a problem of its own on top of the settings.
- **The critic again knows better than the policy:** on the run-up (decision 43) it scores full drive .66 and the policy's own choice .15.
- **Ruled out: a missing physics slope.** I suspected that the motor's torque limit makes the slope 0. In the MuJoCo version no moment of the winning run has a zero slope at any of 20 commands, and on the run-up it points to more drive.
  A command of exactly 0 is special, because it switches the motor off and the car coasts. That explains the isolated high scores at 0 in the earlier tables.
- **New suspect, missed in the earlier list of differences: `learner.targets.clip`.** NablaPO caps each sample's slope at 3 times the batch median. Here most samples are parked cars. The largest slopes are 23 to 570 times the median (logged at updates 0,
  1220, 2440 and 3660) and 18 to 21% of the samples exceed 3 times. So the rare moments that decide the game weigh hardly more than a parked car. PPO has no such cap. Hypothesis, not tested alone.

### Run 2, fixed before launch

- Arm `demo-starts-ppo-settings`, seed 1, 20M decisions, at most 0.20 USD. NablaPO with the same starts and PPO's noise (.8), discount .995, lambda .9, six layers of 128 for each network, initialization, raw inputs, no value after running out
  of time, and no cap on a sample's weight.
- **Not matched:** following slopes through the physics over 8 decisions (what is being tested), the library's activation (SiLU, PPO has tanh), separate first layers, clipping of raw inputs at 10, NablaPO's learning rates and its data per update, and noise that is
  fixed instead of learned.
- **Reading.** Sustained win: settings are enough to make NablaPO learn it, and single changes can then find which one. No win: with PPO's settings the way of improving the policy, or one of the differences left, is the obstacle.

### Result of run 2: PPO's settings do not make NablaPO win either

Seed 1. **Cut short:** the six-layer networks train more slowly, so the run hit its time limit after 18.5M of 20M decisions. The saved policies were scored afterwards on CPU. Original Kinetix, normal start: **0 of 227 policies win**, averaged or newest.
Won training games stayed at 15 to 18%.

| Policies taking over along the controller's run | Wins (#), hazard (x), neither (.) |
|---|---|
| Run 2, start of training | `.............xxxx##` |
| Run 2, 1M decisions | `.............x#####` |
| Run 2, 18.5M decisions (last) | `.............x#####` |
| PPO with its own settings, 11.5M to 15.2M | `.............######` |
| PPO with its own settings, 15.7M | `...################` |

- **PPO's settings help only near the goal.** The last five points are learned within 1M decisions and hold, where noise .8 alone gives three. Nothing on the run-up is learned after that.
- **The cap on a sample's slope is not the only obstacle:** it was off here.
- **The failure looks different from run 1.** At 16M decisions the critic itself sees little on the run-up: .07 for nearly every command at decision 43, where run 1's critic gave full drive .66. So a critic that knows better than its policy is not
  common to all failures. Which of the changed settings did this is unknown. (The probe discounts with .99, this run with .995. That does not explain a gap of this size.)
- **Not settled:** PPO also stood still until 15.2M decisions, then jumped at 15.7M. This run went 2.8M past that point without a jump, so it is behind PPO, but a later jump is not excluded. One seed.
- **Conclusion.** By the rule fixed before launch, the obstacle is the way NablaPO improves its policy or one of the differences left (activation, learning rates, data per update, learned noise). These runs do not separate those.

## Where NablaPO and PPO part on Car-Ramp

All of this uses saved policies, on CPU, in the MuJoCo version. No training. Tools: `reference/ramp_command.py`, `reference/update_direction.py`.

### One command on the ramp decides the game

The average first-motor command at decision 52 of the winning run, where the car is on the ramp (+1 is towards the goal):

| Decisions of training | NablaPO, noise .2 | NablaPO, noise .8 | NablaPO, PPO's settings | PPO with NablaPO's settings | PPO |
|---|---|---|---|---|---|
| 4M | -.12 | -.82 | -.06 | -.01 | -1.02 |
| 10M | -.58 | -.86 | -.78 | -.49 | -1.17 |
| 13M | -.73 | -.77 | -.86 | -.57 | -1.21 |
| 15.2M | -.46 | -.65 | -.67 | -.57 | +2.20 |
| Last | -.69 | -.92 | -.75 | -.70 | +3.58 |

**Corrected on 2026-12-29.** The PPO column was wrong (+.23, +.28, +.56, +1.18, +2.08), and so was the conclusion "the PPO run that wins never brakes". My copy of PPO's network used tanh after the first layer, where Kinetix has ReLU. All PPO numbers in this chapter that
came from the copy are measured again. The wins of PPO in original Kinetix were scored with the real network and stand. `tests/test_learner_audit.py` now compares the copy with the real network.

**All runs learn to brake on the ramp first, the winning PPO run too.** Between 13M and 15.2M decisions PPO switches to full drive. The others never do. So the runs part in getting out of braking, not in falling into it.

It is the cause, not a side effect. Only the command on the ramp is replaced, without noise. Wins from nine moments of the winning run (decisions 8 to 52):

| Policy | Its own command | Replaced |
|---|---|---|
| NablaPO, noise .8 | 0 of 9 | full drive: 6 of 9 |
| NablaPO, PPO's settings | 0 of 9 | full drive: 9 of 9 |
| PPO, 19.9M | 9 of 9 | braking: 0 of 9 |

- **Correction:** "nothing on the run-up is learned" (runs 1 and 2) is wrong. The run-up is good enough. The braking hides it. From the normal start full drive on the ramp ends in the hazard, because these policies do not back up first.

### Runs 1 and 2 made braking the right choice

Games with the training noise of .8, from decisions 28 to 52. The physics limits a command to 1 after the noise is added:

| Average command on the ramp | NablaPO's policies | PPO's policy |
|---|---|---|
| -.8 | 0% won, up to 8% hazard | 0% won, up to 12% hazard |
| 1, the most a NablaPO target allows | 0 to 12% won, 71 to 92% hazard | 4 to 38% won, 62 to 83% hazard |
| 2.4 (PPO learned up to 3.6) | 4 to 79% won | 92 to 100% won |

- NablaPO caps its targets at 1 (`learner.targets.action_bound`). A policy at 1 plays full drive only half of the time with this noise. PPO has no cap, so it can drown out its noise. **I raised the noise and left the cap, so runs 1 and 2 were not a fair test.** The cap was not in
  the list of differences. That list was made by hand. The full one: [nablapo-vs-ppo.md](nablapo-vs-ppo.md).
- ~~It does not explain the failure at noise .2~~ **Wrong, see the last result of this chapter.** I concluded this because full drive on the ramp wins 100% there from decisions 48 and 52.

### Slopes against trial and error, for the same state, critic and noise

How the average payoff of a window changes when all its first-motor commands move together. MuJoCo differences over .002, not NablaEngine's own derivatives. 128 windows, one standard error in brackets.

| Policy and critic | Decision | True | Slopes, as NablaPO follows them | Trial and error, as PPO |
|---|---|---|---|---|
| NablaPO, noise .8, end | 40 | +.003 (.000) | +.002 (.008) | +.003 (.001) |
| | 44 | -.008 (.001) | +.011 (.021) | -.007 (.001) |
| | 52 | -.215 (.050) | +.82 (.98) | -.35 (.12) |
| PPO, 14.7M | 40 | +.008 (.004) | +.046 (.046) | +.009 (.006) |
| | 52 | +.566 (.079) | +3.83 (4.31) | +.399 (.109) |
| | 60 | +.003 (.001) | +.085 (.004) | +.001 (.001) |
| PPO, 15.7M | 40 | +.362 (.036) | +2.24 (.71) | +.330 (.057) |
| | 44 | +.497 (.060) | +5.82 (.89) | +.411 (.100) |

- Trial and error agrees with the truth at every point tested. The slopes are about 4 to 40 times noisier, and at some points clearly wrong. (PPO's rows corrected on 2026-12-29, see above.)
- The clear errors come from commands outside the limits: they pass on the slope at the limit (`clamp_grad = "ste"`), although moving them changes nothing. Without these the slopes agree with the truth within their (large) error.
- **At the end of training an exact method would also brake** (true -.215 at decision 52). So bad slopes do not explain why the trained policy stays there. They may have led it there.
- **Correction:** I wrote that the critic knew full drive on the run-up pays and that the policy did not follow. That held eight commands at full drive at once. Moving the policy's commands from where they are changes almost nothing (.003), so there was
  little to follow.

### Protocol: lift the cap, then swap the signal. Fixed before launch. EXPERIMENTAL

- **Run A,** `demo-starts-ppo-uncapped`: run 2 with one change, targets may reach 3 in place of 1.
- **Run B,** `demo-starts-ppo-trial`: run A with one change, the improvement direction comes from trial and error (return minus the critic's value, times the noise played) in place of slopes. Same window, critic, size of step, targets and fit.
- Seed 1, up to 20M decisions or the time limit, at most 0.20 USD each. What is left goes to a second seed of both. Measure: wins from the normal start in original Kinetix, without noise, and the command at decision 52.
- **Reading.** A wins: the cap was the obstacle, and slopes are good enough here. A fails and B wins, on both seeds: the slopes hurt on this level. Both fail: neither is shown, the differences left are data per update, learning rates, activation and learned noise. Both
  win: compare how soon, a second seed is needed for any claim.
- B gets 4,096 decisions per update where PPO gets 131,072, so its signal is noisier than PPO's. A failure of B alone says little.

### Result: the cap was the obstacle, and slopes help

Seed 1, all 20M decisions, commit 2bb0227. Original Kinetix, normal start, no noise. Every fourth saved policy was scored (61 per run).

| Run | Change | Averaged policies that win | First win seen | Command on the ramp, end |
|---|---|---|---|---|
| Run 2 | PPO's settings, cap at 1 | 0 of 227 (all scored) | never | -.75 |
| **A** | cap at 3 | **59 of 61** | **update 80, .33M decisions** | +2.97 |
| **B** | A with trial and error in place of slopes | 51 of 61 | update 800, 3.3M (newest policy: 640, 2.6M) | +2.57 |
| PPO, same starts, for reference | its own learner | all from its first win on | 18.4M | +3.58 |

- **By the reading fixed before launch: the cap was the obstacle, and slopes are good enough here.** The slopes do not hurt on this level. The learner with slopes wins about 8 to 10 times sooner than the same learner without them. One seed.
- The noise of the slopes along the winning run, measured above, is real but did not keep the learner from winning.
- With slopes the last ten scored policies all win, and the share of won training games stays at 94 to 99% from the first 2.5M decisions on.

### Protocol for the rest of the 1 USD. Fixed before launch

1. **Repeat:** A and B with seeds 2 and 3, 1,220 updates (5M decisions). Claim "slopes help on this level" only if A wins before B on all three seeds.
2. **Which change was needed:** the two arms that never won, with only the cap raised. `demo-starts-uncapped` (NablaPO's recipe, noise .2) and `demo-starts-noise-uncapped` (noise .8). Seed 1, 1,220 updates. A failure at 5M decisions does not exclude a later win.
3. **No hint:** `normal-starts-ppo-uncapped`, seed 1, 20M decisions. Only this one can be compared with the paper's PPO. I expect it to fail, because from the normal start the car must first drive away from the goal, and nothing shows it why.

### Result: slopes win sooner on all three seeds. Without the hint nothing is learned

Commit 4794c78. Original Kinetix, normal start, no noise. First win of a saved policy (one every 20 updates), averaged policy, in decisions:

| Seed | A, slopes | B, trial and error |
|---|---|---|
| 1 | .33M | 3.0M |
| 2 | .25M | .98M |
| 3 | 1.06M | never in 5M |

- **By the rule fixed before launch, slopes help on this level:** A wins before B on all three seeds. Same window, critic, step size, targets and fit. Only the direction differs. B is NablaPO with PPO's kind of signal, not PPO itself.
- **Not stable on every seed:** A's seed 2 wins from update 60 on and then loses the level again. The last five averaged policies, from 4.6M decisions on, all end in the hazard. Seeds 1 and 3 keep it to the end.
- **No hint (`normal-starts-ppo-uncapped`, seed 1, 20M decisions): 0 of 41 scored policies win**, and 8 training games were won, all in updates 14 to 16 (corrected on 2026-12-30, this said none). As expected. So the level as Kinetix sets it is **not solved** by NablaPO. The winning runs all had the hint in training.
- One launch of `demo-starts-uncapped` crashed on the GPU at its start (`CUDA_ERROR_ILLEGAL_ADDRESS`), cause unknown. The retry found the old folder and stopped. Launched again from this commit.

### Result: raising the cap alone is enough, with NablaPO's own recipe

Seed 1, 1,220 updates (5M decisions). Original Kinetix, normal start, no noise. The only change from the arm that never won is `learner.targets.action_bound`, 3 in place of 1:

| Arm | Cap 1, 20M decisions | Cap 3, 5M decisions | First win, averaged policy |
|---|---|---|---|
| NablaPO's recipe, noise .2 | 0 of 244 | **51 of 61, every one from the first win on** | update 200, .82M |
| The same with noise .8 | 0 of 244 | 47 of 61, every one from the first win on | update 280, 1.15M |

- **None of PPO's settings are needed.** One number in NablaPO's recipe stopped it. One seed each, so noise .2 against .8 cannot be ranked.
- The newest (not averaged) policy at noise .8 ends in the hazard in its last four saves, as A's seed 2 did. At noise .2 this did not happen.
- **What it does not show:** a win without the hint, a win on another level, or that 3 is a good value elsewhere. PPO with NablaPO's settings has no cap and still failed, so that failure has another cause.
- **The default is unchanged (1).** All earlier NablaPO results, also those on the levels it lost, were made with the cap at 1.

## Spend ledger

| Date | Item | USD |
|---|---|---|
| before 2026-12-28 | Prior PlayGrad work, estimate from handoff, unreconciled | 8.10 |
| 2026-12-28 | Modal image build, CPU | about 0.01 |
| 2026-12-28 | Pilot attempt 1, no GPU visible to JAX, nothing trained, 90 s | about 0.03 |
| 2026-12-28 | Pilot attempt 2, one L4 for 16.6 min | about 0.31 |
| 2026-12-28 | Cartpole study, 30 runs | about 3.3 |
| 2026-12-28 | Full-length Cartpole, seed-0 screens, `rounded-policy`, 18 new-seed runs, unseen starts | about 6.7 |
| 2026-12-28 | PPO comparison, 12 PPO runs, two speed runs, scoring | about 2.3 |
| 2026-12-28 | Walker and Hopper, 12 PPO runs and one repeat, two speed runs, scoring | about 2.0 |
| 2026-12-28 | Action-noise test, five scoring containers | about 0.6 |
| 2026-12-28 | The levels where PPO does worst: seven training runs and four engines compiled | about 1.4 |
| 2026-12-28 | Level check: searches, panel in two simulators, compilation | about 3.4 |
| 2026-12-28 | Car-Ramp with `demo-starts`, one training run | about 0.19 |
| 2026-12-29 | Car-Ramp, PPO with the same starts, one training run of 6 min. Scored on CPU | about 0.13 |
| 2026-12-29 | Car-Ramp, PPO with NablaPO's settings, one training run of 3 min. From the run time, because other apps ran at once. Scored on CPU | about 0.07 |
| 2026-12-29 | Car-Ramp, NablaPO with noise .8, one training run and its scoring, 9 min. From the run time | about 0.16 |
| 2026-12-29 | Car-Ramp, NablaPO with PPO's settings, one training run of 9 min, stopped by its time limit. From the run time. Scored on CPU | about 0.17 |
| 2026-12-29 | Car-Ramp, runs A and B, two training runs of at most 8 min. From the run time. Scored on CPU | about 0.28 |
| 2026-12-29 | Car-Ramp, follow-ups: seeds 2 and 3 of A and B, no hint, only the cap raised (two arms), one crash. From the run time | about 0.55 |
| 2026-12-29 | Engine steps and slopes on eight levels, one container of 3 min, no training. From the run time | about 0.05 |
| 2026-12-29 | Thruster slope, six runs of 5M decisions, and the cap on Swing-Up, one run of 20M. Three containers of 4 to 6 min. From the run time. Scored on CPU | about 0.27 |
| 2026-12-29 | Swing-Up at cap 1.4 (three seeds) and 3 (two seeds), 6M decisions each. Two containers of about 4.5 and 4 min. From the run time. Scored on CPU | about 0.15 |
| 2026-12-29 | Swing-Up with practice starts along the scripted win: NablaPO three seeds of 5M decisions, PPO three seeds of 79M. Four containers of about 4 min. From the run time. Scored on CPU | about 0.27 |
| 2026-12-29 | Swing-Up with practice starts, NablaPO at noise .8, three seeds of 5M decisions, one container of about 5 min. From the run time. Scored on CPU | about 0.09 |
| 2026-12-29 | Swing-Up without help, NablaPO at noise .8, three seeds of 6M decisions, one container of about 5 min. From the run time. Scored on CPU | about 0.08 |
| 2026-12-29 | Swing-Up without help, games spread over time, three seeds of 6M decisions, one container of about 4.5 min. From the run time. Scored on CPU | about 0.08 |
| 2026-12-29 | Swing-Up without help, frozen settings, seeds 4 to 7, 6M decisions each, one container of about 5.5 min. From the run time. Scored on CPU | about 0.10 |
| 2026-12-30 | Swing-Up without help, PPO on NablaEngine, three seeds of 39M decisions, one container of about 6 min, and a first launch that stopped at once. From the run time. Scored on CPU | about 0.11 |
| 2026-12-30 | Swing-Up without help, cap 2, seven seeds of 6M decisions, two containers of about 5.5 and 4 min. From the run time. Scored on CPU | about 0.17 |
| 2026-12-30 | The Swing-Up recipe on Hopper, Walker and Car-Ramp, three seeds of 6M decisions each, three containers of about 6.5 min. From the run time. Scored on CPU | about 0.34 |
| 2026-12-30 | The Swing-Up recipe on six more levels, three seeds of 6M decisions each, six containers of 5 to 8 min. From the run time. Scored on CPU | about 0.66 |
| 2026-12-30 | Random pushes that last, three levels, three seeds each. Six containers of 2.5 to 5.5 min, three of them stopped early by a bug of ours. From the run time. Scored on CPU | about 0.38 |
| 2026-12-30 | Sweep, experiment 1: five arms on Car-Ramp, four seeds of 6M decisions each. Ten containers of 5.5 to 6.5 min. From the run time. Scored on CPU | about 0.99 |
| 2026-12-30 | Sweep, the one fix: four Car-Ramp runs of 16M decisions. Four containers of under 6 min. From the run time. Scored on CPU | about 0.41 |
| 2026-12-30 | Car-Ramp: four new NablaPO seeds of 16M decisions, PPO with and without the pushes, three seeds of 39M each. Four containers of about 5.5 min, two of about 8.5 min. From the run time. Scored on CPU | about 0.68 |
| 2026-12-30 | The frozen setup on Car-Launch, Rail and Swing-Up, three new seeds of 16M decisions each. Seven containers of 3 to 6.5 min. From the run time. Scored on CPU | about 0.67 |
| | **Total since the authorization, metered until 02:28 UTC on 2026-12-29, then by run time** | **about 26.74 of 27.80** |

From 02:29 UTC on 2026-12-29 other apps (`many-programs-*`) ran in the same workspace, so its metered total no longer measures PlayGrad alone.

The owner authorized 20 USD of further Modal spend on 2026-12-28, counted from the image build row. On 2026-12-29 the owner added 0.40 USD for two NablaPO runs on Car-Ramp. Later that day the owner added 1 USD for experiments.
Ten containers launched before the ten-minute limit was known ran up to 20 minutes. Every later one stayed under ten.

## 2026-12-29. Audit of NablaPO against PPO

The owner asked for every difference. The earlier lists were made by hand from PPO's settings and could not show what only NablaPO has. Full list: [nablapo-vs-ppo.md](nablapo-vs-ppo.md), kept complete by `tests/test_learner_audit.py`. CPU only, no cost.

- **New, not tested: thrusters.** A thruster command below 0 has slope exactly 0 (0 at -.05, not 0 at +.05), because `clamp_grad` repairs only the range -1 to 1 and thrusters use 0 to 1. 32 of 74 levels have thrusters. With noise .2 a thruster that is learned off can hardly
  come back. Whether this has cost a level is unknown: Thruster-Goal has a thruster too.
- **New, does not matter here:** inputs cut at 10 standard deviations. Along Car-Ramp's winning run 0 to 2 of 679 inputs are cut.
- **Found on the way:** the wrong PPO copy, corrected above.

## 2026-12-29. Bug audit of our own code

The owner asked for all remaining bugs. Read line by line: the level translation, scoring, observations, the bridge to NablaPO, the PPO bridge, starts from the controller's run, every scoring and analysis script used in this study.
Then measured. What decides a result is about 2,500 lines of ours. It exists because Kinetix runs on its own physics, Jax2D, and NablaEngine needs MuJoCo models, so every level had to be translated.

**Bugs found and fixed**

| Bug | Effect |
|---|---|
| `stability_score.act` limited NablaPO's command to [-1, 1] before the test noise, while training and PPO's scores limit the sum. A full command could only be weakened | Noisy scores of NablaPO were too low when its commands exceed the limit. Car-Ramp's winning policies with cap 3: 22 to 28% of noisy games in place of 61 to 100% at noise .2. Results without noise are unaffected, and no conclusion here used these numbers |
| `noise_test.py` did the same to both methods, as its protocol said | PPO's results on Cartpole at .4 were too low. The conclusion stands, corrected above |

**Checked and right**

- **Rules, all 74 levels, one decision at a time from the same state** (`tests/test_level_steps.py`, new, runs on every push): the policy sees the same (largest difference 3e-7), is paid the same (1e-7), and 185 of 186 decisions that end a game
  end the same way. The other is a grazing touch in `l/grasp_easy`. Planted bugs are caught: wrong pay, reversed motors, lost gravity. The separate code for bodies that score without colliding
  is never used: no level has such a pair.
- **NablaEngine 1.0.5 moves like MuJoCo** (`reference/engine_probe.py`, eight levels, first check of this version): median speed difference 3e-6 on Car-Ramp, Swing-Up, Car-Swing-Around, Lorry and Thrust-Aim, except in a few decisions.
- **Its slopes are right.** Where the motion has no jump, its own derivative agrees with differences of MuJoCo in 98 to 100% of cases after one decision, on all eight levels, and no slope was missing or not finite. After eight decisions 92 to 100% on seven levels. On Walker 8 of
  10 and 5 of 5, too few to say. Measured against NablaEngine's own differences, after eight decisions: 92 to 100% on the five levels without a walking robot, 81 to 85% on Hopper, 82 to 83% on HalfCheetah, 56 to 60% on Walker (21 of 36).
  There the differences themselves are rough, so this does not separate a wrong slope from a wrong difference.
- Ten solver iterations are enough: ten and 200 give the same motion.

**Found, not bugs of the translation, not changed**

- **After eight decisions most cases have a jump on the walking robots.** Smooth: Swing-Up 93%, Thrust-Aim 77%, Car-Swing-Around 67%, Car-Ramp 47%, Lorry 44%, Hopper 12%, HalfCheetah 11%, Walker 4%. In the others no slope describes the change exactly, or rounding hides it. **This does not make the slope useless, see the next section.** NablaPO still learns the robots
  fastest, so a small smooth share does not by itself stop it.
- **Box against box differs between NablaEngine and MuJoCo** on Hopper, Walker and HalfCheetah: by more than .01 in 31, 51 and 60% of decisions with such a contact, in none without. Average difference to the original over all decisions: .56, .60 and .41 in NablaEngine, .52, .57 and .37 in MuJoCo.
  Both are soft-contact models, and the policies win in the original. MuJoCo's older box routine (`nativeccd=disable`) may remove it. Not tried on 1.0.5.
- **Wheels with strong motors jump between two speeds every half-step, also in the original** (8 and 26 rad/s on Cartpole). A small difference in a contact swaps the two, so wheel spin can differ by 15 rad/s and more after one decision while the car drives the same. Wheels hop more in ours: 17.6 against 10.4 units of up and down over 24
  test drives. Other contact settings made one of the two better and the other worse.
- **Thrusters below 0 have no slope**, as noted above. This is where our bridge meets NablaPO's recipe: the bridge declares -1 to 1 for thrusters, as Kinetix does, but only 0 to 1 acts. Untested whether it costs a level.

**Not checked:** engine steps and slopes on the other 66 levels, 1.0.5 with `nativeccd=disable`, noise tests of Walker, Hopper and HalfCheetah with the corrected order, and the code of old experiments that no current result uses.

## 2026-12-29. Do jumps make the slopes useless? Mostly not

The audit above counted cases where the motion has a jump. That is a strict test of tiny changes, and the owner was told that only 4 to 12% of the robots' slopes are usable. **That was wrong.** What learning needs is that a step of
normal size along the slope raises the score. `reference/slope_use.py` tries it: the saved NablaEngine slopes, a step of .1 per command, played both ways in MuJoCo for 8 decisions. Guessing gives 50%. No critic, no GPU.

| Level | Step raises the score | Real gain / promised gain, median | Within a factor of 2 | Largest / median slope |
|---|---|---|---|---|
| Thrust-Aim | 100% | 1.00 | 98% | 2 |
| Car-Ramp | 95% | .77 | 83% | 2 |
| Swing-Up | 94% | .99 | 84% | 3 |
| HalfCheetah | 92% | .73 | 77% | 3 |
| Lorry | 91% | .99 | 69% | 4 |
| Car-Swing-Around | 87% | .91 | 65% | 7 |
| Walker | 84% | .46 | 44% | 19 |
| Hopper | 80% | .73 | 54% | 17 |

- The direction is mostly right, jumps included. The size is not to be trusted on Walker and Hopper, where a few slopes are up to 19 times the usual one. NablaPO's cut at 3 times the median is meant for these.
- This is the pay within 8 decisions only. It says nothing about the critic's slope, which must carry everything later, and which was the noisy part on Car-Ramp's ramp.
- So smoothing the engine's contact slopes (`contact_surrogate`) is not the first thing to try.

## 2026-12-29. Before the thruster test and the cap test: what had to be fixed

The owner asked what else to fix before spending. Checked on CPU, no cost.

**Two of the three levels proposed for the cap test were unsuitable, and earlier notes here already said why.**

- `l/car_swing_around`: its goal ball rolls away by itself in our version, not in the original. It starts .007 inside a wall. Kinetix tolerates overlaps up to .01, MuJoCo pushes the ball out. A pair `gap` has no effect in this MuJoCo version, and a softer contact for
  the pair (time constant .3 to 10) still lets it roll. **Not fixed, do not train on it.** With no commands, no other level has a goal or hazard more than .104 from its place in the original after 48 decisions. Now part of `tests/test_level_steps.py`, which had missed it because one decision is too short.
- `l/h6_lorry`: a win is about 1.5% luck as authored.

**Can the settings matter at all?** Hand-written winning runs with NablaPO's noise of .2, 24 games each (`reference/command_limits.py`), in PlayGrad's MuJoCo version, not in original Kinetix:

| Level | Full power sent as 1 | Full power sent as 3 |
|---|---|---|
| `l/h15_swing_up` | 0 | 24 |
| `l/h2_car_ramp` | 17 | 24 |
| `l/car_swing_around` | 12 | 9 |

| Level | "Off" sent as 0 | "Off" sent as -1 |
|---|---|---|
| `m/h16_thrustcontrol_right` | 5 | 24 |
| `l/h12_platformer_1` | 19 | 24 |
| `l/h5_flappy_bird` | 6 | 24 |

- The cap can matter on Swing-Up, not on Car-Swing-Around.
- The owner asked whether a negative thruster command should be an error, and 0 be used for off. Kinetix declares -1 to 1 for all six and clips thrusters to 0 to 1 without a word. An error is not possible in training, because noise makes half of the zeros negative.
  Keeping the policy's aim at 0 or above would hurt: noise then turns the thruster on half of the time. So a policy must be able to aim below 0, and what it needs is a slope there.

**Written and tested:** `thruster-slope` (`playgrad.transfer.ThrusterSlopeTask`): the command of a thruster that is off gets the slope it has when it turns on, as NablaPO's own repair does at -1 and 1. Motors, level, reward and scoring are unchanged. In training an off thruster pushes with
1e-4 of its power. `uncapped`: NablaPO's recipe, normal starts, targets up to 3. Both arms train on CPU in `tests/test_stability.py`. The scorer now refuses a run without saved policies in place of reporting 0 of 0.

### Protocol. Fixed before launch. The owner approved up to .60 USD for it on 2026-12-29

1. **Thrusters.** `m/h16_thrustcontrol_right`: PPO needs about 80M decisions, one thruster must go off and on again, nothing has to move away from the goal first. Arms `fp32-targets` and `thruster-slope`, seeds 1, 2 and 3, 1,220 updates (5M decisions), one container per arm.
   Measure: decisions until ten saved averaged policies in a row win in original Kinetix without noise. Claim "helps" only if `thruster-slope` is earlier on all three seeds. If a seed is cut by the time limit, compare up to the shorter run and say so.
2. **Cap.** `l/h15_swing_up`, arm `uncapped`, seed 1, 4,880 updates (20M decisions). Comparison: the same recipe with cap 1 never won there in 20M (0 of 244 policies, seed 1). Claim only if ten in a row win. A failure does not show that the cap is harmless.
   My expectation: uncertain. The level also has a detour, and nothing shows the learner the way.

Cost: three containers, at most .58 USD, about .45 expected. Scored on CPU.

### Result: with the cap at 3 one seed wins Swing-Up. The thruster test is inconclusive

**Corrected later the same day:** this section was headed "the cap was what blocked Swing-Up". Two more seeds at cap 3 did not win, see "Swing-Up at cap 1.4 against 3" at the end. The numbers below stand, for seed 1 only.

Commit 6333dfd. All seven runs completed. Averaged policy, original Kinetix, normal start, no noise, one policy every 20 updates.

**Cap, `l/h15_swing_up`, seed 1, 20M decisions.** The only change is `learner.targets.action_bound`:

| | Cap 1 (commit 199aa03) | Cap 3 |
|---|---|---|
| Training games won, on NablaEngine | 0 of 77,824 | 141,218 of 141,286 from 3.3M decisions on, first win at .10M |
| Saved policies that win in original Kinetix | 0 of 244 | 34 of 244, 29 of them in a row from 3.1M to 5.4M decisions |
| Last policy in original Kinetix | loses | **loses** |

- **By the rule fixed before launch the claim holds: with the cap raised, NablaPO's own recipe wins this level from the normal start, without a hint.** One seed. The paper's PPO wins at most 18% in 100M decisions. My expectation was "uncertain", because of the detour.
- **It does not stay won in the original.** On our version of the level the policy keeps winning and gets faster. In the original the same policies get slower, until the clock runs out at 256 decisions:

| Update | 240 | 760 | 900 | 1100 | 1200 | 1320 | 1340 |
|---|---|---|---|---|---|---|---|
| Decisions to win, PlayGrad's MuJoCo version | 115 | 179 | 135 | 126 | 123 | 121 | 121 |
| Decisions to win, original Kinetix | 161 | 234 | 195 | 204 | 228 | 253 | not won |

- So this is a difference between the two physics, which training makes use of, not a policy that forgets. With the same commands both games stay within .1 for about 60 decisions and are .3 to .4 apart after 100.
- **Not the elbow stop.** An earlier note here blamed the stop of the loose elbow. Seven other settings of the stop, from soft to stiff and heavily damped, give the same gap. The cause was found later: Jax2D's position correction of joints, see the last section.

**Thrusters, `m/h16_thrustcontrol_right`, 5M decisions:**

| Seed | Without the slope: training wins | policies that win | With the slope: training wins | policies that win |
|---|---|---|---|---|
| 1 | 0 | 0 of 61 | 921 | 0 of 61 |
| 2 | 6,015 | 9 of 61, not ten in a row, none at the end | 80 | 0 of 61 |
| 3 | 0 | 0 of 61 | 61,495 | 47 of 61, ten in a row from 1.3M, all of the last ten |

- **By the rule the claim "helps" is not allowed:** it needed an earlier sustained win on all three seeds, and there is one on one seed. Without the slope there is none.
- With the slope training reached the goal on three seeds of three, without it on one of three. That fits the idea but was not the measure fixed before, and three seeds are few.
- **The larger problem on this level is another one:** in both arms runs find the goal and lose it again, and end resting about 2.4 from the goal, where the reward for being near is as high as it gets without flying. So the missing slope is at most a part of what holds this level back.

### Why a win is found and lost again on `m/h16_thrustcontrol_right`

From the logs and saved critics of the six runs above, no new training. `reference/critic_memory.py` compares a saved critic with the winning run of seed 2 (update 800, goal after 66 decisions).

| Saved critic | Policy then | Critic on the winning run, start to goal | Critic on what the policy does | Really worth |
|---|---|---|---|---|
| true worth of the winning run | | .68 to 1.0 | | |
| with the slope, seed 3, update 1220 | wins | .73 to .95, dips to .57 | .73 to 1.0 | the same |
| without, seed 2, update 610, just after its first wins | stands near the goal | .19 to .47 | .35 to .39 | about .04 |
| without, seed 2, update 1220 | stands near the goal | -.32 to .18 | .01 to .04 | about .02 |
| with, seed 1, update 1220 | stands near the goal | 0, down to -.37, then 1.0 to 1.6 at the goal | 0 | 0 |
| with, seed 2, update 1220 | stands near the goal | .06, down to -.29 | 0 | 0 |

- **The critic does learn from the win, and then unlearns it.** Seed 2 without the slope: at update 820 it predicts .69 at the start and .65 is what the policy gets. At 1220 it predicts .04.
- **The policy follows the critic, so the teaching is not too weak, it points the wrong way.** In the runs that lost the win, the 8-decision score that training climbs is higher for the policy's own commands than for the winning ones at most of the points checked. A stronger pull would hold it at the wrong place more firmly.
- **How the second win of seed 2 was lost:** about 50 wins and no crashes per update until 834, then 29 to 70 crashes per update from 837 to 844. At 840 the critic predicts .88 for a policy that crashes (-.57). Then crashes and wins both stop, the critic's values sink over hundreds of updates and nothing brings the win back. What set off the crashes is not known.
- **Likely reason it is not kept, not tested:** the critic is fitted only on the newest 4,096 decisions, 8 from each of 512 games. Once no game wins, no win is in its data. PPO's configs here use 64 to 512 decisions from each of 2,048 games per update, and limit how far one update moves the policy.
- NablaPO has a switch for this: `configs/tech/replay_starts.toml` starts windows from states of earlier updates (`learner.collector.replay_steps`). It is off in the bench recipe used here.
- **A difference from NablaPO that the audit missed:** NablaPO starts its games at random ages so that they are spread over the episode. `CanonicalEnv.with_age` in PlayGrad ignores this, because the generic limit of 1,000 steps does not fit the 256 here. So all 512 games run in step: in the runs that never won, 98 to 99% of the timeouts fall in updates in which more than 200 games end together. It cannot explain how seed 2 lost its second win, because its games were spread out by then. It may make the first win harder to find. Not tested.

## 2026-12-29. Should the cap follow the noise? 1 + k x noise

The owner's question: NablaPO's targets stop at 1 and training adds noise of .2, so a policy that wants full power gets less. The cap of 3 is arbitrary. Would 1 + k x noise do? CPU only, no cost, no training. 100 games per cap, the same noise for every cap.

**Setup check.** Mean power that arrives when full power is asked for: .92 at cap 1, .98 at 1.2, .998 at 1.4, 1.00 at 1.6 and 3, as expected. The earlier 24-game results come out the same (Swing-Up 0 and 24, Car-Ramp 17 and 24), but only in PlayGrad's MuJoCo version: that is where they were measured, which the table above did not say. In original Kinetix the first 24 games give 0 and 2, and 9 and 24.

| Wins of 100 at cap | 1 | 1.2 | 1.4 | 1.6 | 3 |
|---|---|---|---|---|---|
| `l/h2_car_ramp`, hand-written, original | 32 | 88 | 99 | 100 | 100 |
| `l/h2_car_ramp`, hand-written, ours | 66 | 100 | 100 | 100 | 100 |
| `l/h15_swing_up`, hand-written, ours | 0 | 17 | 100 | 100 | 100 |
| `l/h15_swing_up`, hand-written, original | 0 | 2 | 14 | 10 | 10 |
| the same, no noise on commands of exactly 0 (`--still`) | 98 | 100 | 100 | 100 | 100 |
| `l/h15_swing_up`, original, trained policy of update 560 (`reference/cap_policy.py`) | 0 | 70 | 97 | 99 | 99 |
| the same, update 900 | 0 | 99 | 100 | 100 | 100 |
| the same, update 1100 | 0 | 99 | 100 | 100 | 100 |

**Why the hand-written Swing-Up run loses in the original at every cap.** Not lost power: all of it arrives at cap 3. The run switches the motor off (exactly 0) when the link is already faster than the motor. In both games a command is a target speed, so the least noise on a 0 makes the motor brake hard. Noise only on these commands gives 3 wins of 40, noise only on the others 40 of 40. All losses are timeouts. In our version the same run has more time to spare. So that row says nothing about caps. The trained policies ask for full power in 94 to 98% of decisions and are the fairer test there. They are from one seed, trained with cap 3.

**Is it the rule, or just 1.4?** Noise doubled to .4, so 1 + 2 x noise is 1.8:

| Wins at cap | 1.2 | 1.4 | 1.8 | 3 |
|---|---|---|---|---|
| `l/h2_car_ramp`, original, of 100 | 55 | 84 | 96 | 100 |
| `l/h2_car_ramp`, ours, of 60 | 40 | 57 | 60 | 60 |
| `l/h15_swing_up`, ours, of 60 | 0 | 2 | 55 | 60 |

- **At the noise in use, k = 2 (cap 1.4) is the smallest k tested that matches cap 3 on both levels.** k = 1 is not enough.
- The needed cap grows with the noise: 1.4 is enough at .2 and not at .4. At .4 k = 2 is close to cap 3 but a little below, so it is the least that will do, without a margin.
- **This shows only that the levels can be won at these caps.** Whether NablaPO learns as well at 1.4 as at 3 is untested. The default cap stays 1.

### Protocol: training on Swing-Up at cap 1.4 against 3. Fixed before launch. The owner approved up to .25 USD for it on 2026-12-29

**What runs.** `l/h15_swing_up`, normal starts, from scratch, 1,480 updates (6.06M decisions). Arm `cap-noise` (cap 1 + 2 x noise = 1.4), seeds 1, 2 and 3. Arm `uncapped` (cap 3), seeds 2 and 3. Seed 1 of `uncapped` is the run of commit 6333dfd, counted up to update 1,480. Only the cap differs.

**What it answers.** Is the Swing-Up win more than one lucky seed? Does NablaPO learn as well at 1.4 as at 3?

**Measure.** A seed is solved if ten saved averaged policies in a row (one every 20 updates) win in original Kinetix, normal start, no noise. Second number: decisions until the first of these ten. Wins in training on NablaEngine are reported next to it, because this level is known to be won there and lost in the original: a seed that wins in training only is a failure to carry over, not a failure to learn.

| Result | Reading |
|---|---|
| Both caps solve all three seeds | The rule works here and the win is solid. Next: a level that is already solved, before 1 + 2 x noise is proposed as default |
| Cap 3 solves all three, 1.4 none or one | Learning needs more room than winning. Drop k = 2 |
| 1.4 solves all three, cap 3 none or one | The rule is better than the arbitrary number |
| Anything between | No claim about which cap is better. Three seeds are few |
| Fewer than two seeds solved in each arm | The first win was partly luck. No claim for Swing-Up |

**Cost.** Two containers, one after the other. The second starts only with what is left of the .25 after the first. Expected .17 in all. Scored on CPU.

### Result: Swing-Up at cap 1.4 against 3. The first win was mostly luck

Commit 68e9abd. All five runs completed, 1,480 updates (6.06M decisions). Only `learner.targets.action_bound` and the seed differ. Averaged policy, original Kinetix, normal start, no noise, 74 saved policies per run.

| Cap | Seed | Training games won on NablaEngine | Saved policies that win in the original | Solved |
|---|---|---|---|---|
| 1.4 | 1 | 0 | 0 of 74 | no |
| 1.4 | 2 | 0 | 0 of 74 | no |
| 1.4 | 3 | 0 | 0 of 74 | no |
| 3 | 1 (commit 6333dfd) | 37,325 | 34 of 74, 29 in a row | yes, from 3.1M |
| 3 | 2 | 0 | 0 of 74 | no |
| 3 | 3 | 1 | 0 of 74 | no |

- **By the rule fixed before launch (fewer than two seeds solved in each arm): no claim for Swing-Up, and none about which cap is better.** One seed of six wins.
- **So the cap is not what decides.** The replays above still show that a cap of 1 with noise .2 is too weak for this level. Raising it is needed there but does not make NablaPO find the way.
- **What the other five do.** The three runs at cap 1.4, and seed 2 at cap 3, push one way at full power and hold the upper link out at 1.4 rad, about 1.9 from the goal against 2.2 to 2.3 when hanging. Seed 3 at cap 3 pushes one way with the pendulum almost hanging. None of them swings back. It is the same trap as on Thruster-Control-Right: the nearest place that can be held.
- **How seed 1 found it.** At updates 158 and 159, 49 and 387 of the 512 games won together, while the policy was still changing a lot from one update to the next. The wins vanished and came back several times before they stayed.
- **Likely reason, not tested:** all games start alike, run in step and follow one policy with noise of .2, so 512 games are close to one attempt. The slopes look 8 decisions ahead and favour moving nearer. Finding a way that leads away from the goal first is then left to chance.

### Protocol: Swing-Up with the same starts for NablaPO and PPO. Fixed before launch. EXPERIMENTAL. The owner raised the budget by .25 USD for it on 2026-12-29, at most .55 in all

**The owner's idea.** Practice starts along the scripted winning run, for both methods. 70 of 74 levels have a scripted run that wins in our version and can supply them. Tried before on Car-Ramp only.

**What runs.** `l/h15_swing_up`, both on NablaEngine, half of the training games start at a random moment of the winning run (107 decisions), half normally. Seeds 1, 2 and 3 each.

- NablaPO: arm `demo-starts-uncapped`, its own recipe with cap 3, 1,220 updates (5M decisions).
- PPO: `ppo-nabla-demo`, Kinetix's released recipe, 600 updates (79M decisions). It has no cap.

**What it answers.** Swing-Up runs fail mostly because they never find the win. Once both are shown the way, does the learner with slopes learn it from fewer decisions?

**Measure.** Original Kinetix, normal start, no noise. PPO's average action, NablaPO's averaged policy. Decisions until the first of ten saved policies in a row that win. NablaPO is saved every .08M decisions, PPO every .13M up to 2.1M and then every .52M. First single win and wins in training are reported too.

| Result | Reading |
|---|---|
| NablaPO is earlier on all three seeds | With the same help, NablaPO needs fewer decisions on this level |
| Mixed, or within PPO's saving interval | No claim |
| PPO wins on all three, NablaPO on none | The trouble is in NablaPO, not only in finding the win. It had 5M decisions, PPO 79M: compare up to 5M and say so |
| Neither has ten in a row | The starts are not enough, or training makes use of the difference between the two physics. Look at the wins in training |

Every result here has outside help. None counts as solving the level as Kinetix sets it, and none can be compared with the paper's PPO. NablaPO and PPO differ in more than slopes (network, noise, data per update).

### Result: with the same starts PPO learns Swing-Up on every seed, NablaPO does not

Commit f6a1f68. All six runs completed. Original Kinetix, **normal start**, no noise. Decisions in millions:

| | Seed | First win | Ten saved policies in a row win from | Last ten saved policies |
|---|---|---|---|---|
| NablaPO, 5M | 1 | .33 | never (longest: seven) | none win |
| | 2 | .57 | .90 | none win |
| | 3 | never | never | none win |
| PPO, 79M | 1 | 3.7 | 3.7 | all win |
| | 2 | 15.7 | 15.7 | all win |
| | 3 | 5.8 | 5.8 | all win |

- **By the table fixed before launch: mixed, so no claim that NablaPO needs fewer decisions.** PPO is the reliable one: three seeds of three, and it keeps the win to the end of training. NablaPO has one of three and keeps none.
- NablaPO had 5M decisions. Within the first 5M only PPO's seed 1 had won. Whether NablaPO's seed 3 would win later is not known.
- **When NablaPO finds the way it is much sooner:** .33M and .57M against 3.7M to 15.7M for a first win. This is on two seeds of three, so it is a hint only.

**Two separate failures of NablaPO.** The same policies in PlayGrad's MuJoCo version, normal start, every 40th update for NablaPO and selected ones for PPO:

| | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| NablaPO wins in our version | every one checked from .41M to the end | every one checked from .90M to the end | never |
| PPO's first win in our version | 2.6M | 15.2M | 5.8M |

1. **Seed 3 learned only the help.** About half of its training games are won to the end, the share that starts along the run, and it never wins from the normal start. It stops 1.72 from the goal at best, as the runs that push one way and hold still. PPO got over this on all seeds.
2. **Seeds 1 and 2 did not forget.** They keep winning in our version and lose in the original.

**Why the wins do not carry over: little margin, and less with more training.** Same policies, our version, with gravity or motor power changed by 2 or 5%, nine cases each:

| | About 1.4M (NablaPO), 39M (PPO) | End of training |
|---|---|---|
| NablaPO, seeds 1 and 2 | 9, 9 | 6, 6 |
| PPO, seeds 1, 2 and 3 | 8, 9, 9 | 7, 7, 9 |

Gravity 2% higher is enough to lose for both NablaPO policies at the end. So a small difference between the two physics decides. PPO's policies lose margin too, but still win in the original. PPO trains with much more noise, which may be why. Not tested.

This result has outside help and does not count as solving the level as Kinetix sets it.

### Result: why wins on NablaEngine are lost in the original on Swing-Up. Free CPU check, 2026-12-29

**The cause is one shortcut in Jax2D.** When a joint has opened a little, Jax2D moves both bodies together without turning them (`baumgarte_coefficient_joints_p` = .7), in every solver pass. NablaEngine and MuJoCo do not. On a fast swinging arm this changes the motion.

**Same commands, four runs of trained NablaPO policies.** Mean distance of the ball from the original's, in PlayGrad's MuJoCo version .13 after 80 decisions and .36 after 100. Distance from the original with 16 times finer steps:

| After decisions | 20 | 40 | 60 | 80 | 100 |
|---|---|---|---|---|---|
| Original as it is | .016 | .051 | .066 | .170 | .465 |
| Original, position correction off | .019 | .051 | .053 | .007 | .032 |
| PlayGrad's version (MuJoCo) | .014 | .054 | .015 | .037 | .102 |
| PlayGrad's version, 16 times finer steps | .006 | .012 | .014 | .009 | .026 |

- With fine steps both games agree, so masses, motor, gravity and stops are the same in both. **PlayGrad's version has no error here. It is nearer to the fine-step motion than the original.**
- More solver passes (40, 160) or full joint stiffness in the original change nothing.

**All saved policies of the six runs, normal start, no noise** (`reference/joint_correction.py`). The second game is a diagnostic. It is not the original, and wins there do not count:

| Run | Original: wins, last ten, ten in a row from | Correction off: wins, last ten, ten in a row from |
|---|---|---|
| NablaPO 1 | 13 of 61, 0, never | 57 of 61, 10, .33M |
| NablaPO 2 | 14 of 61, 0, .90M | 52 of 61, 10, .90M |
| NablaPO 3 | 0 of 61 | 0 of 61 |
| PPO 1 | 125 of 163, 10, 3.7M | 145 of 163, 10, 3.1M |
| PPO 2 | 111 of 163, 10, 15.7M | 122 of 163, 10, 15.2M |
| PPO 3 | 140 of 163, 10, 5.8M | 140 of 163, 10, 5.8M |

- **NablaPO's later losses on seeds 1 and 2 are this gap, not forgetting.** Both methods trained on the same NablaEngine and were tested in the same original, so the gap is not an unfair start for one of them. PPO's policies tolerate it, NablaPO's do not.
- **Seed 3 is a failure of the learning itself.** No physics explains it.
- With the gap out of the way NablaPO is earlier on two seeds of three and never wins on the third. Still no claim that it is faster.
- **Copying the shortcut is not solved.** Moving the bodies the same way before each step of our version does not bring it nearer to the original (.37 after 100 decisions, was .36).
- Checked on Swing-Up only. Other levels with fast jointed bodies may be affected.

### Result: why NablaPO's seed 3 never learns Swing-Up with practice starts. Free CPU check, 2026-12-29

**It fails at one decision: the first.** PlayGrad's MuJoCo version, no noise, averaged policies, `reference/first_push.py`:

- Started at points of the scripted winning run, seed 3 wins from every tested point from decision 2 on, at updates 300, 600 and 1,200. From the exact start it never wins. There it pushes left, two decisions later right.
- **With only the first command forced to the right, the policies of updates 300, 600, 900 and 1,200 all win**, after 114 to 122 decisions.
- The raw first command, by update:

| Update | 20 | 40 | 60 | 80 | 120 | 200 | 1,200 |
|---|---|---|---|---|---|---|---|
| Seed 1 | -1.28 | .38 | .41 | 1.96 | 2.98 | 3.02 | 2.99 |
| Seed 2 | -1.75 | -.52 | .56 | 1.35 | 1.97 | 1.02 | 2.99 |
| Seed 3 | -1.27 | -.38 | -1.66 | -1.82 | -2.79 | -2.43 | -2.96 |

All three first go left. Seeds 1 and 2 cross to the right by update 60, seed 3 turns back.

**The critic knows better, the slope points the wrong way.** Original Kinetix, seed 3's critic at update 610, the first motor held for eight decisions from the start (`reference/command_values.py`):

| Command | -1 | -.75 | -.5 | -.25 | 0 | .25 | .5 | .75 | 1 |
|---|---|---|---|---|---|---|---|---|---|
| Score | .032 | .009 | -.016 | -.024 | .001 | .141 | .305 | .414 | .414 |

Right is worth 13 times left, with a dip between them. NablaPO follows the slope where it stands, and at -1 that points further left. The slope is not missing: the recipe passes on the slope at the limit (`clamp_grad = "ste"`).

**The noise is too small to see over the dip.** Average change of the score per unit to the right when left is held, 200 noise draws, standard error in brackets:

| Noise | Around -1 | Around -3, where the policy is |
|---|---|---|
| .2 (NablaPO) | -.042 (.001) | .000 (.000) |
| .4 | -.037 (.001) | .000 (.000) |
| .8 | -.015 (.004) | -.001 (.000) |
| 1.0 (PPO at its start) | +.003 (.006) | -.002 (.000) |
| 2.0 | +.066 (.011) | -.005 (.002) |

At cap 3 the raw command is so far outside that no noise in this table points it to the right. This holds left for all eight decisions. A policy that turns right after one good push makes the dip easier to cross than this table says.

**Reading.** One seed. The method is stuck in a local best, not blind: it has the better answer in its critic and never tries it. That PPO's larger noise is what saves PPO here is likely, not tested. The failed Swing-Up runs without help also push one way and hold still, which looks the same but was not checked.

### Note: true hinges instead of springs between free bodies. Free CPU check, 2026-12-29

Kinetix and PlayGrad both treat every body as free (x, y, angle) and hold jointed bodies together afterwards. PlayGrad does it with springs (MuJoCo `connect`). A tree of true hinges cannot open at all. Swing-Up's arm rebuilt that way, same masses, motor law, elbow stop and commands:

- NablaEngine's model check accepts it (hinge at the body's origin, the ball merged into its rod). Not run on a GPU.
- All four recorded runs win, as in our version and unlike the original. Mean ball distance after 100 decisions: .007 from the fine-step motion (springs: .107), but .469 from the original (springs: .364).
- So it is nearer to true physics and slightly further from the original. It does not help policies carry over.
- 49 of the 50 levels with joints have no closed loop of joints and could be built so. `l/car_swing_around` has one loop.
- Open: speed, quality of the slopes. Changing it would change the training physics, so earlier runs would not be comparable.

**Trained policies on the true-hinge arm.** Every second saved policy of NablaPO and every sixth of PPO, counted from the last, normal start, no noise, CPU. All were trained on the spring version in NablaEngine:

| Run | True hinges: wins, last ten | Springs (our MuJoCo version): wins, last ten |
|---|---|---|
| NablaPO 1, 2, 3 | 29, 25, 0 of 31. Last ten: 10, 10, 0 | 29, 26, 0 of 31. Last ten: 10, 10, 0 |
| PPO 1, 2, 3 | 25, 21, 24 of 28. Last ten: 10, 10, 10 | 25, 21, 24 of 28. Last ten: 10, 10, 10 |

What was learned with springs works with true hinges, with the first win at the same save in every run. So the springs did not teach a wrong motion, and NablaPO's seed 3 fails for another reason. How a run trained with true hinges learns was not tested.

### Swing-Up with practice starts, read in the training game itself

From the training records on NablaEngine: half of the games start normally, half along the scripted win, with each method's own training noise. Decisions from which at least 99% of the training games are won until the end of training (windows of 20 updates for NablaPO, single updates for PPO):

| | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| NablaPO (5M) | .41M | .90M | never, 51% at the end |
| PPO (79M) | 4.2M | 15.9M | 6.6M |

The owner's reading (2026-12-29): training and playing on NablaEngine shows whether a method learns, original Kinetix shows whether it carries over to another physics. Both are reported from here on.

### Protocol: Swing-Up with practice starts, noise .8 in place of .2. Fixed before launch. EXPERIMENTAL. Approved by the owner on 2026-12-29, at most .17 USD

**What runs.** NablaPO, arm `demo-starts-noise-uncapped`, seeds 1, 2 and 3, 1,220 updates (5M decisions). One change from the runs at noise .2 (commit f6a1f68, arm `demo-starts-uncapped`): `learner.window.act_noise` .8.

**What it answers.** Seed 3 never tried the right first push. Does more random trying stop NablaPO getting stuck?

**Measure.** A seed has learned the level if ten saved averaged policies in a row win from the normal start without noise.

1. **Main: in the training physics.** PlayGrad's CPU version of the level, which moves as NablaEngine does. The share of training games won on NablaEngine is reported next to it. It is not a fair measure across the two noises, because more noise can lose a game by itself.
2. **Second: carrying over.** The same policies in original Kinetix, and the last ten.

| Result in the training physics | Reading |
|---|---|
| All three seeds learn | Consistent with small noise being the cause of the failure. Three seeds against two of three is a hint, not proof |
| Seed 3 learns, another does not | Which seed gets stuck changes. More noise alone does not make it reliable |
| Seed 3 does not learn | More noise alone is not enough at this cap. Look at its first push |

If all three learn but later than at noise .2 (.4M and .9M), that is the price of the noise and is reported. The default stays .2 whatever the result.

### Result: at noise .8 NablaPO learns Swing-Up on all three seeds, and the wins carry over

Commit d54aa4d. All three runs completed. Practice starts for all, played from the **normal start** without noise. Decisions in millions, ten saved policies in a row win from:

| | Training physics: seeds 1, 2, 3 | Last ten win | Original Kinetix: seeds 1, 2, 3 | Last ten win |
|---|---|---|---|---|
| NablaPO, noise .2 | .33, .90, never | 10, 10, 0 | never, .90, never | 0, 0, 0 |
| **NablaPO, noise .8** | **.33, .33, .33** | **10, 10, 10** | **.57, .33, .33** | **10, 10, 10** |
| PPO | 3.1*, 15.2*, 5.8* | 10, 10, 10 | 3.7, 15.7, 5.8 | 10, 10, 10 |

*PPO's training physics here is the original with the position correction off, which gave the same numbers as our version for NablaPO at both noises. PPO is saved every .13M to .52M decisions, NablaPO every .08M.

- **By the table fixed before launch: consistent with small noise being the cause.** 57 of 61 policies win on every seed in the training physics, 54 or 55 of 61 in the original.
- The first push goes to the right at every save from update 20 on, on all seeds. At noise .2 all three first went left.
- Training games won: at least 99% from .41M to the end on all seeds, in spite of the larger noise.
- **More reserve as well.** With gravity or motor power changed by 2 or 5%, the policies win nine of nine cases at 1.4M and at the end on all seeds. At noise .2 seeds 1 and 2 fell from nine to six. I took this for the likely reason the wins carry over. The next result weakens that: a policy without help also wins nine of nine and still loses in the original.

**What it does not show.**
- The noise was chosen after seeing seed 3 fail, on the same level and seeds. It needs new seeds or other levels before any claim.
- Both methods had help. It is not a win on the level as Kinetix sets it, nor comparable with the paper's PPO.
- On Car-Ramp noise .8 did not learn sooner than .2 (1.15M and .82M, one seed each), and on Hopper and Walker it is untested.
- The default stays .2.

### Protocol: Swing-Up without help at noise .8. Fixed before launch. EXPERIMENTAL. Approved by the owner on 2026-12-29, at most .17 USD

**What runs.** NablaPO on `l/h15_swing_up`, every game from the normal start as Kinetix sets it, new arm `uncapped-noise` (cap 3, noise .8), seeds 1, 2 and 3, 1,480 updates (6.06M decisions). One change from the arm `uncapped` at the same length: action noise .8 in place of .2. There one seed of three won, and lost it in the original at the end.

**What it answers.** Does more random trying let NablaPO find the swing by itself?

**Measure.** Averaged policy, normal start, no noise. A seed has learned the level if ten saved policies in a row win. In the training physics (PlayGrad's CPU version) and in original Kinetix. Also the last ten, and the number of training games won.

| Result | Reading |
|---|---|
| All three seeds learn, in the original too | NablaPO on NablaEngine wins, without help, a level where the paper's PPO wins at most 18% in 100M decisions. Three seeds on one level. Next: new seeds and other levels with the setting frozen |
| Some do | More noise is not enough to find the swing reliably. Compare with one of three at .2, no claim that it is better |
| None | Finding the win, not learning it, is the obstacle. Noise at each decision does not produce a planned detour |

The noise was chosen on this level with help. The default stays .2 whatever the result.

### Result: without help more noise does not make NablaPO find Swing-Up reliably

Commit ba3e48e. All three runs completed, 1,480 updates (6.06M decisions). Normal starts only. Averaged policy, no noise, ten saved policies in a row win from:

| Without help | Training physics: seeds 1, 2, 3 | Last ten win | Original Kinetix: seeds 1, 2, 3 | Last ten win |
|---|---|---|---|---|
| Noise .2 (earlier runs) | .98M, never, never | 10, 0, 0 | 3.1M, never, never | 0 for seeds 2 and 3, seed 1 lost it after 5.4M |
| Noise .8 | 2.79M, never, never | 10, 0, 0 | 2.79M, never, never | 0, 0, 0 |

Training games won at noise .8: 23,762, 906 and 0.

- **By the table fixed before launch: more noise is not enough to find the swing reliably.** One seed of three, as at noise .2.
- **Seed 2 found the win and forgot it.** It won 906 training games between updates 27 and 127, once 499 of the 512 games within five updates, then none for the rest of the run. **It won because of the noise:** at update 40 the newest policy wins 6 of 8 noisy games and none without noise. By update 60 it wins neither. No saved averaged policy ever won.
- Seed 3 never won a game. It ends 2.1 from the goal.
- **Seed 1 keeps the win in the training physics and loses it in the original** in the last ten saves. It wins nine of nine cases with gravity or motor power changed by up to 5%, so that check does not predict what happens in the original.
- With practice starts the same setting learned on three of three. So for this level the obstacle is finding and keeping the first wins, not learning from many of them.

**Observation, not a tested cause.** All 512 games run in step here, so wins arrive in one burst, followed by many updates without any. NablaPO's own code spreads its games over time at the start (`with_age`), PlayGrad's task does not. That is a difference from the released method.

### Protocol: Swing-Up without help, games spread over time. Fixed before launch. EXPERIMENTAL. The owner raised the budget by .10 USD on 2026-12-29, at most .17 for this run

**What runs.** NablaPO on `l/h15_swing_up`, normal starts, no help, new arm `uncapped-noise-spread`, seeds 1, 2 and 3, 1,480 updates (6.06M decisions). One change from `uncapped-noise` (commit ba3e48e): each row's first game starts with a random age of 0 to 255 decisions, so the games do not end together. NablaPO's own code does this, PlayGrad's task left it out. The age draw and the later resets make this a different random run, so the same seed number is not the same run.

**What it answers.** Does a steady trickle of wins, in place of bursts, stop NablaPO forgetting a win it has found?

**Measure.** As before: ten saved averaged policies in a row win from the normal start without noise, in the training physics and in original Kinetix. Also the last ten. For forgetting: training games won in windows of 20 updates. A seed has found the win if it wins at least 100 training games, and has forgotten it if it then wins fewer than 1% in the last 100 updates.

| Result | Reading |
|---|---|
| All three seeds learn | Consistent with the missing spread being a cause of the failures. Then it belongs in the recipe because the released method has it, to be checked on levels that already work |
| Every seed that finds the win keeps it, others never find it | The spread helps keeping, not finding. Few cases, a hint only |
| A seed finds the win and forgets it again | Running in step is not the cause of the forgetting, or not the only one |
| No seed finds the win | Says nothing about forgetting |

In-step runs: one seed of three learned, one found and forgot, one never found.

### Result: with spread-out games two seeds of three learn Swing-Up without help, and keep it in original Kinetix

Commit 5579b78. All three runs completed, 1,480 updates (6.06M decisions). Normal starts only. Averaged policy, no noise.

| Seed | Training games won / not won | Training physics: ten in a row from, wins of 74, last ten | Original Kinetix: the same | Gravity and power cases at the end |
|---|---|---|---|---|
| 1 | 43,602 / 3,812 | .98M, 62, 10 | 1.06M, 61, 10 | 9 of 9 |
| 2 | 51,096 / 1,047 | .33M, 70, 10 | .33M, 70, 10 | 9 of 9 |
| 3 | 0 / 23,670 | never, 0, 0 | never, 0, 0 | |

- **By the table fixed before launch: every seed that found the win kept it, the other never found it.** The spread may help keeping, it does not make finding certain. Two seeds are a hint, not proof: in step, one of two seeds that found it kept it, and lost it in the original.
- **Seeds 1 and 2 won every one of their last 3,631 and 3,644 training games.** They are the first runs without help whose last ten saves win Swing-Up in the original.
- The noise and the spread were both chosen on this level and these seed numbers. New seeds with everything frozen are needed before a claim.

**Why seed 3 fails (CPU, newest policy, no noise).** It swings the arm back correctly, then holds the motor there for the whole game: command -3 at every decision. The winning seeds reverse to +3 around decision 30 to 40. If the reversal is forced for 20 decisions from decision 30 and control is handed back, seed 3 wins at updates 100, 600 and 1,460 (10 are enough at update 100 only). **It has learned the rest and lacks the one switch.**

**Why noise does not find it.** The motor takes commands from -1 to 1. From -3, noise .8 moves the command above -1 in .6% of the decisions, and above 0 in .009%. From -1 it would be 50% and 11%. So a policy at the cap of 3 hardly explores, whatever the noise is set to. The arithmetic is certain. That it is what keeps seed 3 stuck is likely, not tested. The room above 1 is there because noisy games cannot be won at cap 1 (see the cap check), so the two needs conflict.

### Protocol: four new seeds of Swing-Up without help, everything frozen. Fixed before launch. The owner raised the budget by .05 USD on 2026-12-29, at most .17 for this run

**What runs.** NablaPO on `l/h15_swing_up`, normal starts, no help, arm `uncapped-noise-spread` unchanged from commit 5579b78, seeds 4, 5, 6 and 7, 1,480 updates (6.06M decisions). None of these seeds played a part in choosing the noise or the spread. The level did.

**What it answers.** How often does NablaPO learn this level by itself?

**Measure.** Main: a seed has learned the level if ten saved averaged policies in a row win and the last ten all win, normal start, no noise, in the training physics. Reported separately: the same in original Kinetix. Seeds 1 to 3 are not added to the count, because the settings were chosen on them.

| Seeds of four that learn it in the training physics | Reading |
|---|---|
| 3 or 4 | NablaPO usually learns this level by itself. Next: PPO on the same physics without help for a direct comparison, and other levels |
| 2 | It can, not reliably. Finding the reversal is the next problem |
| 0 or 1 | The two wins of the last run were probably luck. No claim |

For each seed that fails: does it find the win and forget it, or never find it? Is its motor command stuck at the cap, as with seed 3?

### Result: two of four new seeds learn Swing-Up without help

Commit c9f7574, training code identical to 5579b78. All four runs completed, 1,480 updates (6.06M decisions). Normal starts only. Averaged policy, no noise.

| Seed | Training games won / not won | Training physics: ten in a row from, wins of 74, last ten | Original Kinetix: the same | Gravity and power cases at the end |
|---|---|---|---|---|
| 4 | 48,411 / 2,201 | .41M, 69, 10 | .57M, 67, 10 | 9 of 9 |
| 5 | 37,734 / 6,260 | 1.72M, 53, 10 | 2.79M, 45, 10 | 9 of 9 |
| 6 | 0 / 23,681 | never, 0, 0 | never, 0, 0 | |
| 7 | 0 / 23,670 | never, 0, 0 | never, 0, 0 | |

- **By the table fixed before launch: NablaPO can learn this level by itself, not reliably. Finding the reversal is the next problem.** Four seeds are few: two of four fits a true rate anywhere from about 7% to 93% (95% interval).
- **Every seed that finds the win keeps it, now four of four with spread-out games, in the original too.** The failing seeds never win a single training game. (Seeds 1 to 3 are part of this count, the settings were chosen on them.)
- Both failures end like seed 3: swing back, then the motor held one way at the cap for the whole game. Seed 7 wins when the reversal is forced for 20 decisions, as seed 3 did. **Seed 6 does not, even with 40,** so it lacks more than the one switch.

**Can random trying free a stuck policy? (CPU, seeds 3, 6 and 7 at update 600, 24 games each.)**

| Trying | Decisions in which the motor turns round | Games won, seeds 3, 6, 7 |
|---|---|---|
| As trained: command near 3, new noise at each decision | 0.0% | 0, 0, 0 |
| Command held to the motor's range first | about 10% | 0, 0, 0 |
| Same, each random draw kept for 20 decisions (diagnostic, not part of NablaPO) | 8 to 12% | 1, 0, 0 |

- As trained the noise does nothing for these policies. Making it act does not produce wins at a rate that 24 games can see. **So the cap alone is not the explanation:** seeds 1, 2, 4 and 5 also have about 95% of their commands beyond the motor's range and found the win.
- NablaPO's own option for more varied starts, `replay_starts`, starts windows from earlier states of a noisy policy (its noise is .1). Untested here. It cannot supply a win no game has reached.

### Protocol: PPO on Swing-Up without help, on the same physics. Fixed before launch. The owner raised the budget by .10 USD on 2026-12-30, at most .17 for this run

**What runs.** PPO (`ppo-nabla`: Kinetix's released PPO recipe, trained on NablaEngine) on `l/h15_swing_up`, normal starts, no help, seeds 1, 2 and 3, 300 updates of 131,072 decisions each (39.3M). NablaPO got 6.06M. Physics, level, reward and inputs are those NablaPO trained on. The learner, its settings and its network are PPO's own, so this compares the two methods as released, not one setting.

**What it answers.** Does PPO find this win by itself on the same physics, and after how many decisions?

**Measure.** Average action, normal start, no noise. Main: a seed has learned the level if ten saves in a row win and the last ten all win, in the training physics. Separately the same in original Kinetix. Saves are .13M decisions apart up to 2.1M and .52M after that, NablaPO's .08M. Also the training games won.

NablaPO without help, for comparison: two of four on the new seeds 4 to 7. Seeds 1 to 3 (two of three) were used to choose its settings. PPO's settings were not tuned on this level here.

| PPO seeds of three that learn it | Reading |
|---|---|
| 0 | NablaPO finds in 6M decisions a win PPO does not find in 39M. With three seeds against four this is a strong hint, not proof |
| 1 or 2 | No claim about which finds it more often. Compare the decisions needed |
| 3 | PPO is more dependable here. NablaPO is at most faster when it works |

**First launch, commit b6ba9a2: no training.** All three runs stopped at once, because the plain PPO path accepts nine old levels and Swing-Up was not one of them. The practice-start variant adds its level, the plain one did not, and I had not tried it on the CPU first. About 15 s of GPU time, under .01 USD. Fixed in `reference/ppo_study.py` the same way, with a test of the exact path a GPU job takes. PPO's settings are unchanged. The second launch has a limit of 420 s, so that both stay within .17.

### Result: PPO finds the Swing-Up win without help too, on two seeds of three, and needs more decisions

Commit 641855b. All three runs completed, 300 updates (39.3M decisions). Normal starts only. Average action, no noise.

| PPO seed | Training games won in the last 3.9M decisions | Training physics: ten in a row from, wins of 87, last ten | Original Kinetix: ten in a row from, wins of 88, last ten |
|---|---|---|---|
| 1 | 100% | 14.2M, 49, 10 | 16.8M, 44, 10 |
| 2 | 0% | never, 0, 0 | never, 0, 0 |
| 3 | 99.99% | 11.0M, 55, 10 | never, 12, 0 |

- **By the table fixed before launch: no claim about which method finds the win more often.** PPO two of three, NablaPO two of four on new seeds. The numbers are too small to separate them.
- **NablaPO needs fewer decisions when it works:** .41M and 1.72M against 11.0M and 14.2M. After 6M decisions, NablaPO's whole run, no PPO seed had won a training game.
- **In GPU time the gap is smaller.** From the start of training to the first of ten winning saves: NablaPO about 5 and 15 s, PPO about 21 and 27 s, same kind of GPU, without PPO's compilation (15 s). A PPO decision is much cheaper than a NablaPO decision. NablaPO's times are read from the times of its saved files.
- **The paper's 18% must not be used as PPO's result on our physics.** That is another game and another measure. I expected PPO to mostly fail here. It did not.
- In the original at the end: NablaPO's two learned seeds both win, PPO's one of two. Seed 3 wins the last ten with the original's joint position correction switched off, so its loss is the known physics gap. Too few to compare.
- **PPO's failed seed never finds the win either, in 39M decisions.** Finding it is hard for both.

### Why some seeds never find the Swing-Up win: they park at the cap. CPU only, no new training

Newest policy, no noise, every save up to update 800 of the runs without help at noise .8. **j** jiggles: the motor turns round about every 7 decisions and the arm goes nowhere. **P** parks: the motor pushes one way for the whole game, as near as it gets without swinging (1.72 from the goal, 2.27 at the start). **s** in between. **W** wins. One letter is 20 updates (.08M decisions).

| Run, cap 3 | Saves 20 to 800 |
|---|---|
| spread 1 | `jjjjjjjssssWWWWWWWWWWWWWWWWWWWWWWWWWWWWW` |
| spread 2 | `PPsWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW` |
| spread 4 | `jjjssWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW` |
| spread 5 | `jjjjjjjjjjjjjjssssWWWWWWWWWWWWWWWWWWWWWW` |
| spread 3 | `jjPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP` |
| spread 6 | `jjjjjjjjjjssPPPPPPPPPPPPPPPPPPPPPPPPPPPP` |
| spread 7 | `jPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP` |
| in step 1 | `jjjjjjjjjjjjjjjjjjjjjssssssssWWWWWWWWWWW` |
| in step 2 | `PPPPsPPPsssPPPPPssssssssPPPPPPPPPPPPPPPP` |
| in step 3 | `jjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjj` |

- **All three failed seeds with spread-out games parked and stayed parked.** Their weakest command after decision 20 is 2.4 to 3.0, so at the cap. Of the runs that parked with weaker commands (0 to 2.3), spread 2 left and won, in step 2 left and came back.
- This refines the earlier note that the cap is not the explanation because winning seeds are out of range too. They are out of range in both directions, turning round. The failed ones are pinned on one side.
- **Hypothesis, not tested in training:** parking is a dead end that looks good, being nearer to the goal than hanging. At a cap of 3 noise .8 turns the motor round in .009% of the decisions, so the learner sees nothing else.

**Is there room for a lower cap?** The four winning policies, commands held to a cap, noise .8, 16 games each:

| Cap | Games won of 64 | Noise turns a pinned motor round |
|---|---|---|
| 1 | 0 | 10.6% of decisions |
| 1.5 | 0 | 3.0% |
| 2 | 60 | .62% |
| 2.5 | 64 | .089% |
| 3 (now) | 64 | .009% |

**Of these caps, 2 is the lowest at which the noisy games can still be won**, and there the noise acts about 70 times as often. Single turns of one decision may still be too short to help: at update 600, commands held to 1 gave no win in 72 noisy games. No default is changed.

### Protocol: cap 2 in place of 3 on Swing-Up without help. Fixed before launch. EXPERIMENTAL. The owner raised the budget by .30 USD on 2026-12-30, at most .33 for this run

**What runs.** NablaPO on `l/h15_swing_up`, normal starts, no help, new arm `cap2-noise-spread`, seeds 1 to 7, 1,480 updates (6.06M decisions). One change from `uncapped-noise-spread`: `learner.targets.action_bound` 2 in place of 3. All seven seeds run, also those that already work: rerunning only the failed ones would flatter any change.

**What it answers.** Do parked policies get out when the noise can still turn the motor round, and do more seeds learn the level?

**Measure.** As before: ten saved averaged policies in a row win and the last ten all win, training physics, then original Kinetix. For the cause: the map of saves (jiggles, parks, swings, wins) of the newest policy, and whether a run that parks for five saves in a row ever leaves.

At cap 3: four of seven learned it (seeds 1, 2, 4, 5), three parked for good (3, 6, 7).

| Result | Reading |
|---|---|
| 6 or 7 learn it, and runs that park get out | Supports the explanation. Then new seeds, and a level that already works, before anything is proposed as default |
| 6 or 7 learn it, none ever parked | Better, but the explanation is not tested |
| 3 to 5 | No clear effect on learning. The map says whether parking changed |
| 0 to 2 | Cap 2 is worse. Drop it |
| Runs still park at 2 for good | Single random turns are too short to help |

### Result: cap 2 does not help on Swing-Up, and policies that park at 2 stay parked

Commit 8d043ed. All seven runs completed, 1,480 updates (6.06M decisions). Only the cap differs from the runs at 3. Averaged policy, no noise, ten saved policies in a row win from:

| Seed | Cap 3: training physics, original | Cap 2: training physics, original | What the newest policy does at cap 2 |
|---|---|---|---|
| 1 | .98M, 1.06M | .82M, 1.06M | jiggles, swings, wins |
| 2 | .33M, .33M | .49M, .49M | wins early |
| 3 | never | never | parks from the first save to the last |
| 4 | .41M, .57M | never | parks from the first save to the last |
| 5 | 1.72M, 2.79M | 1.23M, 1.23M | jiggles, swings, wins |
| 6 | never | never | jiggles and swings a little, never wins, never parks |
| 7 | never | never | parks from the second save on |

- **By the table fixed before launch: 3 of 7 against 4 of 7, no clear effect on learning. And runs still park at 2 for good, so single random turns are too short to help.** My explanation, that noise which can turn the motor round would free them, is not supported. Cap 2 is dropped.
- What stands: parking is a dead end in all of these runs, and a seed that finds the win keeps it (the last ten saves win in both games for all seven such runs at caps 2 and 3).
- No more settings are tried on this level for now. Seven of fourteen runs in all learned it.

**Reading of the numbers so far, no new run.** Every NablaPO seed that learned Swing-Up at cap 3 had done so by 1.8M decisions in the training physics. Whether a run has won a training game is seen without the original game. If a run that has not won by 2M is stopped and started with a new seed, four tries cost at most 8M decisions, less than PPO's 11M and 14M here. At the observed 4 of 7 about 97% of such sets of four would succeed, at a true rate of 25% about 68%. This is arithmetic on seven runs, not a result, and PPO could be restarted too.

### Protocol: one recipe on three more levels. Fixed before launch. EXPERIMENTAL. From the 5 USD the owner added on 2026-12-30

**What runs.** NablaPO with the Swing-Up recipe unchanged (arm `uncapped-noise-spread`: noise .8, cap 3, games spread over time), normal starts, no help, seeds 1, 2 and 3, 1,480 updates (6.06M decisions), on `l/mjc_hopper`, `l/mjc_walker` and `l/h2_car_ramp`. Three containers of up to nine minutes, at most .58 USD, about .33 expected.

**What it answers.** Does one setting work across levels? Hopper and Walker were won with noise .2, cap 1 and games in step (`fp32-targets`). Three settings differ at once. This tests the recipe as a whole and does not say which setting matters.

**Measure.** Averaged policy, original Kinetix, normal start, no noise: ten saves in a row win, and the last ten all win. Also training games won. Known with `fp32-targets`, by its own measure of a sustained win: Hopper 3.7M, 3.0M, 3.0M, Walker 1.0M, 3.0M, 3.7M. On Car-Ramp without help no NablaPO run has won (noise .2, cap 1, one seed), the paper's PPO is at 0%.

| Result | Reading |
|---|---|
| Hopper and Walker 3 of 3 each | The Swing-Up recipe costs nothing there. A candidate for one recipe on all levels, to be checked on more |
| Fewer on either | One recipe does not serve all. Then noise and cap need a rule, not a level-by-level choice |
| Car-Ramp: any seed learns it | First win there without help |
| Car-Ramp: none | Finding a win that needs a detour is unsolved there |

### Result: the Swing-Up recipe wins Hopper and Walker on all six seeds, and Car-Ramp on none

Commit b2ddb19. All nine runs completed, 1,480 updates (6.06M decisions). Noise .8, cap 3, games spread over time, normal starts, nothing changed per level. Averaged policy, original Kinetix, no noise.

| Level | Ten saves in a row win from, seeds 1, 2, 3 | Wins of 74 saves | Last ten | Training games won, last 100 updates |
|---|---|---|---|---|
| Hopper | 2.7M, 3.77M, 3.52M | 41, 38, 32 | 10, 10, 10 | 82%, 58%, 69% |
| Walker | .49M, .49M, .49M | 68, 68, 68 | 10, 10, 10 | 98%, 99%, 98% |
| Car-Ramp | never | 0, 0, 0 | 0, 0, 0 | 0 |

- **By the table fixed before launch: this is a candidate for one recipe on all levels, to be checked on more.** With the former recipe (`fp32-targets`) the sustained win came at 3.7M, 3.0M, 3.0M on Hopper and 1.0M, 3.0M, 3.7M on Walker, by that protocol's measure. So Hopper is about the same and Walker sooner on every seed.
- **Against PPO on the same physics, from the earlier runs (three seeds, 79M decisions):** Walker 21.5M, 16.3M, 21.5M. Hopper never.
- Hopper's training games are won less often than its saved policies suggest, because the noise is large. The averaged policy without noise is what counts here.
- **Car-Ramp is unsolved.** Of about 71,000 training games one was won (seed 3, update 268), and nothing came of it. Swing-Up at 4 of 7 seeds and Car-Ramp at 0 of 3 are the levels that first need a move away from the goal.
- PPO without help has not been run on Car-Ramp on our physics. The paper's PPO is at 0% there.

### Protocol: the same recipe on six more levels. Fixed before launch. EXPERIMENTAL. Approved by the owner on 2026-12-30, at most 1.17 USD

**What runs.** NablaPO, arm `uncapped-noise-spread` unchanged, normal starts, no help, seeds 1, 2 and 3, 1,480 updates (6.06M decisions), on the levels where the paper's PPO does worst that have a hand-written controller and were not yet run: `l/car_swing_around` (2%), `l/car_launch` (40%), `l/rail`, `l/lever_puzzle`, `l/grasp_hard` and `s/h9_explode_then_thrust_over` (0% each). Six containers of up to nine minutes. A run cut off by the time limit is reported as such.

**What it answers.** Are Walker and Hopper typical or special? Which kinds of level does the recipe not do?

**Measure.** Averaged policy, original Kinetix, normal start, no noise. A seed has learned the level if ten saves in a row win and the last ten all win. Separately the training games won, so that a win that does not carry over is not read as a win not found.

**Expectation, written before the run.** The levels that first need a move away from the goal fail. From the earlier look at the wins, a detour of at least .15 is needed on Swing-Up, Car-Ramp and Car-Swing-Around among others.

| Result | Reading |
|---|---|
| Three or more levels learned by at least two seeds | The recipe is useful beyond walkers. PPO on the same physics follows on those levels only |
| One or two | Useful on some. Same follow-up |
| None | Its wins are limited to walkers, Hopper and part of Swing-Up. Finding the win comes first |

### Does it matter how the learner tries? CPU only, no training. `reference/random_tries.py`

Random commands in place of the learner's, normal start, PlayGrad's MuJoCo version. NablaPO draws new noise at every decision (1/30 s). Here each random command is held for a number of decisions.

| Each random command held for | Car-Ramp, random commands only | Swing-Up, random commands only | Car-Ramp, stuck policy (seed 1) with random stretches | Swing-Up, stuck policy (seed 3) with random stretches |
|---|---|---|---|---|
| 1 decision, as in NablaPO | 0 of 200 | 0 of 200 | 0 of 60 | 0 of 60 |
| 10 | 0 of 200 | 0 of 200 | | |
| 20 | 2 of 200 | 0 of 200 | 0 of 60 | 2 of 60 |
| 40 | 5 of 200 | 0 of 200 | 0 of 60 | 5 of 60 |

- **Nudges that change at every decision cancel out and never won. Pushes that last about a second win now and then on both levels,** on Car-Ramp without any policy, on Swing-Up on top of the stuck one. In training 1 of about 71,000 Car-Ramp games was won.
- The random commands here use the full range of the motor and replace the policy's. This is not NablaPO's noise with a longer hold, but an upper hint of what longer pushes can do. The lengths were chosen by hand, and few games were won.
- On Car-Ramp the long pushes also end in the hazard in more than half of the games.
- It fits what is known: with practice starts, which hand out wins, NablaPO learns both levels. The paper's PPO with a pretrained network wins Car-Ramp at once in 5% of games and is at .76 after 1M decisions, from scratch 1B decisions give 0.
- Untested: whether NablaPO learns from such rare wins.

### Result: the recipe learns none of the six levels

Commit 034a870. All 18 runs completed, 1,480 updates (6.06M decisions). Averaged policy, original Kinetix, no noise: 0 of 74 saves win in every run.

| Level | Paper's PPO | Training games won, seeds 1, 2, 3, of about 24,000 each | Random commands, new at each decision: games won of 100 | Random commands held for 40 decisions: won of 100 |
|---|---|---|---|---|
| Car-Swing-Around | 2% | 8, 0, 0 | 0 | 4 |
| Car-Launch | 40% | 2, 2, 1, all before update 20 | 0 | 1 |
| Rail | 0% | 0, 0, 0 | 0 | 1 |
| Lever-Puzzle | 0% | 0, 0, 0 | 0 | 0 |
| Grasp-Hard | 0% | 0, 0, 0 | 0 | 0 |
| Explode-Then-Thrust-Over | 0% | 20, 16, 20 | 0 | 1 |

- **By the table fixed before launch: the recipe's wins are limited to Walker, Hopper and part of Swing-Up. Finding the win comes first.** PPO is not run on these six.
- **The failures are failures to find the win.** Eleven of 18 runs never won one training game (corrected on 2026-12-30, this said ten), the others at most 20 of about 24,000.
- **A few wins are not enough either.** Explode-Then-Thrust-Over was won now and then during the whole run on all three seeds, and nothing was learned from it. Car-Launch was won at the very start and never again. So more varied trying may not be enough by itself.
- Random commands over all eight levels tried so far: 0 of 1,000 games won with a new command at each decision, 12 of 1,000 with commands held for 40 decisions. On Lever-Puzzle, Grasp-Hard and Swing-Up long pushes alone did not win either.

**Working explanation.** The slope tells the learner how to improve the movement it is making. It does not say that a quite different movement wins. The learner looks 8 decisions ahead, the critic stands for the rest, and a critic that has seen no win rates the spot nearest to the goal best. On Walker and Hopper every step nearer is also a step towards the win. Supported by: practice starts, which hand out wins, make both methods learn Car-Ramp and Swing-Up. Forcing the one missing move makes two of three stuck Swing-Up policies win. Not shown: that trying differently in training is enough.

### Protocol: random pushes that last, in training. Fixed before launch. EXPERIMENTAL. Approved by the owner on 2026-12-30, at most .58 USD

**What runs.** NablaPO, new arm `uncapped-noise-spread-tries`, normal starts, no help, seeds 1, 2 and 3, 1,480 updates (6.06M decisions), on `l/h2_car_ramp`, `l/car_swing_around` and `l/h15_swing_up`. One change from `uncapped-noise-spread`: in half of the training games, half of the stretches of 40 decisions replace the learner's command by one random command. No slope comes from a replaced command. The learner, its settings, the level, reward and starts are unchanged. The length of 40 was the best of four tried in `reference/random_tries.py` on two of these levels.

**What it answers.** Two things apart: does training find more wins, and does the learner learn from them?

**Measure.** Found: training games won, among them those won by the policy later in the run. Learned: averaged policy without random pushes and without noise, ten saves in a row win and the last ten all win, in original Kinetix. If a level is won in training and not in the original, the training physics are scored too.

Without the pushes, seeds 1 to 3: Car-Ramp 0, 0, 1 training wins, none learned. Car-Swing-Around 8, 0, 0, none learned. Swing-Up 43,602, 51,096, 0, two learned.

| Result | Reading |
|---|---|
| Any seed learns Car-Ramp or Car-Swing-Around | First win there without help. Then more seeds, the other levels, and the same pushes for PPO |
| Many more training wins, nothing learned on the two car levels | Finding is not enough. Next: practise from states already reached (`replay_starts`) |
| Training wins as rare as before | Random pushes do not help once a policy is in charge |
| Swing-Up: fewer than two seeds learn it | The pushes do harm there |

### Result: with random pushes that last, NablaPO learns Car-Ramp on one seed of three and Swing-Up on three of three

Averaged policy, no pushes, no noise. "Training physics" is PlayGrad's MuJoCo version, every eighth save (sixth for seed 1).

| Level | Seed | Training games won, before | Now | Training physics | Original Kinetix |
|---|---|---|---|---|---|
| Car-Ramp | 1 (5.0M) | 0 | 301 | never | 0 of 61 saves |
| | 2 | 0 | 491 | never | 0 of 74 |
| | 3 | 1 | 34,649 | wins, kept | **62 of 74, first at .98M, every later save wins** |
| Swing-Up | 1 (5.0M) | 43,602 | 18,674 | wins, kept | 57 of 61, first at .33M, kept |
| | 2 | 51,096 | 20,436 | not scored | 65 of 74, first at .74M, kept |
| | 3 | 0 | 8,472 | not scored | **22 of 74, first at 4.26M, kept.** Never learned before |
| Car-Swing-Around | 1 (5.0M), 2, 3 | 8, 0, 0 | 9,421, 7,135, 9,372 | all three win, from about 2.5M, 4.7M and 3.4M | **0 of 61, 0 of 74, 0 of 74** |

Fewer training wins on Swing-Up are expected: random pushes spoil part of the games.

- **By the table fixed before launch: the first win on Car-Ramp without any help.** Next are more seeds, and the same pushes for PPO.
- **Three seeds are few.** Car-Ramp 0 of 3 to 1 of 3 and Swing-Up 2 of 3 to 3 of 3 could each be luck. That training finds wins far more often is clear on all three levels.
- **Finding wins is needed but not always enough.** Car-Ramp seeds 1 and 2 saw 301 and 491 wins, spread over the whole run, and did not learn from them.
- **Car-Swing-Around does not count as a win in Kinetix, and was a mistake to choose.** Its goal ball rolls away by itself in our version and drops to where the car can reach it. In the original it lies still. This journal already said so and said not to train on it
  (2026-12-29, "Before the thruster test"). It was overlooked here and in the six-level run. It only shows that the learner can master the level as NablaEngine plays it, which it could not without the pushes.

**Deviation from the protocol.** Commit 4a8b990 stopped at update 1,220 on all three levels: NablaPO's own scoring during training did not accept the extra trial number in the game state. Training was unaffected. Seed 1 therefore has 5.0M decisions and not 6.06M.
Seeds 2 and 3 ran in full at 1327e29 with the fix. The CPU training tests had that scoring switched off. One test now keeps it on.

## 2026-12-30. The sweep: three linked experiments, approved together

The owner approved all three at once, at most 3.50 USD in total, with the rules below fixed before the first launch. Aim: understand what turns found wins into learning, check it elsewhere, then compare with PPO.

### Protocol, experiment 1: what turns found wins into learning on Car-Ramp? EXPERIMENTAL, at most 1.45 USD

**What runs.** `l/h2_car_ramp`, seeds 4 to 7, 6.06M decisions, normal starts, no hint. Reference: `uncapped-noise-spread-tries`. Each other arm changes one thing:

| Arm | Change | Question |
|---|---|---|
| `uncapped-noise-spread-tries` | none | How often does it work as it is? |
| `tries-window32` | windows of 32 decisions, 128 games in place of 512 of 8. Same decisions and updates | Is the window too short to carry a win back? |
| `tries-replay` | NablaPO's `replay_starts`: windows start from states of the last 400 updates or so | Does it need more varied places to practise from? |
| `tries-own-wins` | half of the new games start along the last 64 games it won itself from the normal start | Does it forget the few wins it finds? |
| `tries-mixed` | pushes of 10, 20, 40 or 80 decisions, one length per game | Is 40 special? |

- `tries-window32`: NablaPO's authors used 32 on their sparse swing-up (1,024 games there, and more noise). Their paper names this weakness: before the first reward the slopes say nothing, so it relies on the critic and longer windows. Fewer games at once is the price of an equal number of updates.
- `tries-replay` plays 1,280 extra decisions per update to fill its memory. They count: 1,128 updates in place of 1,480.

**Learned** means: averaged policy, no pushes, no noise, ten saves in a row win and the last ten all win. Reported for original Kinetix and for the training physics. The rule below uses original Kinetix.

**Why, for each run, on CPU:** were wins found, does the critic rate a winning run high, does the policy's own 8-decision score prefer the winner's commands, was a win kept. The first "no" is where it breaks.

| Result | Next |
|---|---|
| One new arm learns on at least 3 of 4 seeds | It goes to experiment 2 |
| Several do | The one with the most seeds, then the fastest median |
| Only the reference does | It goes to experiment 2 unchanged |
| None does | No experiments 2 and 3. One fix aimed at the step that broke, at most .60 USD, then stop |

With four seeds and four new arms, one can pass by luck: if each seed had one chance in three, about one arm in nine would. So experiment 2 uses new seeds.

### Experiments 2 and 3

- **2, at most 1.45 USD.** The chosen arm against the reference on new seeds: Car-Ramp 8 to 11 and Car-Launch 1 to 3. The chosen arm alone on Swing-Up 4 to 7, Walker and Hopper 1 and 2, to see that nothing got worse. If the reference itself is chosen, it runs alone.
- **3, at most .58 USD.** Only if the chosen arm learns Car-Ramp on at least 3 of 4 new seeds. PPO on the same physics with the same pushes on Car-Ramp and Swing-Up, and without them on Car-Ramp, three seeds each.
- A bug that wastes a run is fixed and rerun only within the 3.50. If the physics looks wrong, the work stops.

### Result of experiment 1: no change passes. Finding wins is no longer the obstacle

Commit 5654f45. All 20 runs completed. Learned: ten saves in a row win and the last ten all win. Training physics: PlayGrad's MuJoCo version, every sixth to ninth save, so there "learned" means the last three scored saves win.

| Arm | Learned, training physics | Learned, original Kinetix | Training games won, seeds 4 to 7 (of about 25,000 to 65,000) |
|---|---|---|---|
| reference | 2 of 4 | **2 of 4** (both from 1.88M) | 29,353, 2,059, 930, 23,806 |
| `tries-own-wins` | **3 of 4** | 1 of 4 (from 2.21M) | 4,610, 47,246, 35,001, 37,233 |
| `tries-replay` | 1 of 4 (corrected on 2026-12-30, this said 2: seed 6 wins 5 of 57 saves, 4 of the last ten) | 1 of 4 (from 3.3M, counting the memory's decisions) | 295, 9,379, 1,060, 269 |
| `tries-window32` | 0 of 4 (two scored) | 0 of 4 | 267, 353, 303, 296 |
| `tries-mixed` | 0 of 4 (one scored) | 0 of 4 | 121, 119, 116, 134 |

With the three seeds of the first test the reference has 3 of 7 in the original.

**By the rule, no new arm learned on 3 of 4 seeds in the original, and neither did the reference. Experiments 2 and 3 do not run.** In the training physics `tries-own-wins` would have passed. The rule was written for the original, so it stands. 3 against 2 of 4 is no proof either.

> **Corrected on 2026-12-30:** the conclusion of the next part, "the critic is where it breaks", is not shown. The table compares critics with what the *winner* earns. A critic rates its own policy. See "Audit of the records" at the end.

**Where it breaks** (`reference/critic_memory.py`, last critic of each run, on the winning run of reference seed 4, 106 decisions, truly worth .35 at the start and .87 at decision 48):

| Run | Wins found? | Critic at decisions 0, 16, 32, 48, 64, 80, 96 of the winning run |
|---|---|---|
| reference 6 | yes | 0, .18, .22, .36, .35, 1.09, .90 |
| reference 5 | yes, won in the original from 1.9M to about 4M, then lost | -.04, -.02, .17, .30, .10, .29, .60 |
| own wins 4 | yes | 0, .42, .41, .36, -.12, -.25, .53 |
| replay 6 | yes | .01, .15, .28, .55, .56, .53, -.20 |
| window32 5 | yes | -.04, -.02, -.02, .04, -.11, .06, .82 |
| mixed 4 | yes | -.04, .03, -.03, .05, -.18, -.57, .86 |

- **All 20 runs found wins, at least 116 each.** Before the pushes most runs found none.
- ~~The critic is where it breaks.~~ (Not shown, see above.) In failed runs it knows the last 20 to 30 decisions and rates the run-up far too low. The policy then has no reason to back up. A longer window did not cure it here, against what the authors' result suggests. It had 128 games at once in place of 512, so this does not show that longer windows are useless.
- **Practising along its own wins, or from remembered states, carries the value further back.** Own wins 4 and replay 6 rate parts of the run-up at .4 to .56.
- **Mixed lengths find the fewest wins.** Most of those pushes are shorter than 40, which `reference/random_tries.py` had shown to win less. 40 was picked with this level in view, so its use elsewhere is open.
- **A second, separate problem: what is learned with own wins does not always carry over.** Seeds 5 and 6 win in the training physics at the end and lose in the original. Seed 5 tips the car up against the right wall and drives up the ramp on one wheel. In the original it then ends in the hazard. Switching off Jax2D's joint correction does not help (16 and 26 of 74 wins against 17 and 24), so this is not the joint difference found on Swing-Up. The cause is not known.
- **Several failures were still improving at the end.** Wins per 74 updates in the last eight blocks: reference 6 from 27 to 164, own wins 4 from 236 to 718, replay 6 from 51 to 242.

### Protocol: the one fix. More training for the runs that failed. At most .60 USD

NablaPO's own recipe trains for 100M decisions, these runs stop at 6M. **What runs:** reference seeds 5 and 6, `tries-own-wins` seeds 4 and 5, 3,900 updates (16M decisions), nothing else changed. **Question:** stuck, or only slow? Only failed runs are repeated, so this says nothing about how often the arm works from the start, nor whether the winners keep winning for 16M.

| Result | Reading |
|---|---|
| Reference 6 and own wins 4 learn in the training physics | Slow, not stuck. The next comparison should give every arm at least 16M |
| They do not | The critic stays wrong. Work on the critic comes before anything else |
| Own wins 5 wins in the original again at the end | Carry-over comes and goes. Pick policies on more than one physics |
| It does not | What it learned depends on our physics |

After this the work stops, as agreed.

### Result of the one fix: slow, not stuck

Commit a547db7. All four runs completed 3,900 updates (16.0M decisions). Up to update 1,480 the three runs compared (reference 5 and 6, own wins 4) win exactly the same number of training games as the short ones, so the extra training is the only difference.

| Run | At 6M, training physics | At 16M, training physics (every 14th or 20th save) | At 16M, original Kinetix, 195 saves |
|---|---|---|---|
| reference 5 | never | wins from 11.3M on (every save scored: 10.7M) | 68 win, 9 of the last ten. Also from 1.9M to about 4M, then not for most of the run |
| reference 6 | never | wins from 6.7M on | **110 win, kept from 7.2M to the end** |
| own wins 4 | never | wins from 7.9M on (every save scored: 7.3M) | 64 win, from 7.5M to about 12M, **then lost** |
| own wins 5 | wins | wins to the end | 21 win, none of the last ten |

- **By the table fixed before launch: slow, not stuck.** All three runs that had never won in our physics learn the level there and keep it.
- **The reference has now learned Car-Ramp in the training physics on all four seeds 4 to 7,** two within about 2M decisions, the others after 6.7M and 11.3M. In the original three of four end with ten wins in a row, the fourth with nine. Seeds 1 and 2 of the first test were not repeated.
  The two longer runs were picked because they had failed, and the two winners were not trained on to 16M. New seeds have to confirm it.
- **Practising along its own wins does not help in the end.** All four seeds win in the training physics, one of four in the original. It makes the policy faster (70 to 90 decisions against 95 to 98), and the faster ways leave less room. Not used further.
- **Why a policy carries over or not.** `own wins 5` balances the car on one wheel, `reference 4` turns it over and drives on two. The same commands played in both games stay within .1 for about 50 decisions. After that the balancing car falls in the original. `own wins 4` turns round
  .2 earlier than it can afford in the original. In the training physics the winners checked win 20 of 20 games with noise of .2, so noise there does not reveal which way is fragile. This is no sign of an error in the physics.

**What the sweep taught**

1. Finding the win was the first obstacle, and the pushes removed it.
2. ~~The second is the critic, which takes millions of decisions to carry a rare win back to the run-up.~~ (Corrected below: the runs that fail lack the first 8 decisions of backing up.) More training was enough for three of the runs that failed. Longer windows, remembered states and own wins are not needed for it, and none beat the reference in the original.
3. Runs of 6M were too short to judge a setup on this level. Earlier "never learned" results at 6M, the six levels above among them, mean "not within 6M".

Experiments 2 and 3 were not run. The sweep cost about 1.40 of the 3.50 approved.

### Protocol: new seeds at 16M, and PPO with the same pushes

Written before any run. The owner approved it on 2026-12-30, at most 1.00 USD.

**What runs, all on Car-Ramp in NablaEngine:** the reference arm on new seeds 8 to 11, 3,900 updates (16.0M decisions). PPO plain (`ppo-nabla`) and PPO with the pushes (`ppo-nabla-tries`), seeds 1 to 3 each, 300 updates (39.3M decisions).

**The pushes for PPO** (`playgrad/ppo_tries.py`) are drawn by the code of NablaPO's: half of the games, half of the stretches of 40 decisions. `tests/test_ppo_tries.py` checks what the physics receives and that nothing else differs from plain PPO. Two differences remain. PPO still learns from its own command in a replaced stretch, which had no effect, so that adds noise to its update and no bias. NablaPO gets no slope there. PPO's games start together, as released, and NablaPO's are spread out.

**Learned:** ten saves in a row win and the last ten all win. Reported for the training physics and for original Kinetix, separately. The training physics decides, because it is what both methods train on. NablaPO saves every 20 updates, PPO every update up to 16 and then every fourth, so the first of the ten saves is the time to compare, in decisions.

| Result | Reading |
|---|---|
| Reference learns on 3 or 4 of the new seeds | Confirmed: the setup learns Car-Ramp. Freeze it and take it to other levels |
| On 2 or fewer | The four seeds were lucky. It is not reliable yet |
| PPO with pushes learns on 2 or 3 of 3, plain PPO on none | The pushes solve the exploring for either method. Compare the decisions needed |
| Neither PPO learns in 39.3M and the reference does | NablaPO needs less training here, at least 2.4 times less for a run that learns by 16M |
| PPO learns sooner than the reference | PPO is the better learner on this level. Say so |

### Result: NablaPO learns Car-Ramp on three of four new seeds, PPO on none of six runs

Commit ec6a3da. All ten runs completed. Every save was played in both games: average action, normal start, no pushes, no noise.

| Run | Training physics: ten in a row from, wins, last ten | Original Kinetix: ten in a row from, wins, last ten |
|---|---|---|
| NablaPO 8 | 10.8M, 64 of 195, 10 | 11.5M, 63, 10 |
| NablaPO 9 | 3.7M, 153, 10 | 4.0M, 147, 10 |
| NablaPO 10 | 5.0M, 133, 10 | 4.8M, 136, 10 |
| NablaPO 11 | never, 0, 0 | never, 0, 0 |
| PPO 1, 2, 3 | never, 0 of 88 each | never, 0 of 88 each |
| PPO with pushes 1, 2, 3 | never, 0 of 88 each | never, 0 of 88 each |

- **By the table fixed before launch: confirmed, the setup learns Car-Ramp.** Three of four, in both games. The level's win carries over on all three.
- **NablaPO needs less training here.** Its three learners needed 3.7M to 10.8M decisions. PPO had not learned after 39.3M, so at least 3.6 times less for the slowest learner and at least 10 times less for the fastest.
- **In GPU time the gap is smaller.** NablaPO's three learners needed about 56, 74 and 162 s of training, PPO trained for about 110 s. So in GPU time this shows an advantage for two of the three seeds only. PPO was not given more time.
- **The pushes alone are not enough for PPO.** Without them PPO never won a training game. With them it won about 1.4% of its games from the second update to the last, without improving.
- **What this does not show.** PPO learns from its own commands and gets no direct credit for a pushed one. NablaPO's slope through the physics does not have that gap in the same way. A PPO with a way of exploring made for it, or with much more training, could do better. The paper's PPO is at 0 after 1B decisions from scratch, in the original game. PPO's settings are the released ones, not tuned here. NablaPO's were chosen on this level with other seeds.
- **Seed 11** won 7,140 training games and their number still rose slowly. Its critic rates the run-up at 0 to .3 where the winner earns .35 to .9. (I called this "the known place". What it lacks is the first 8 decisions, see the next section.)

With seeds 4 to 7 that makes seven of eight seeds in the training physics. Two of those were trained longer only because they had failed at 6M, so three of four on seeds 8 to 11 is the clean number.

## 2026-12-30. Audit of the records

**Why.** The owner asked that the repository says exactly what was done and found, and steers nobody wrong. CPU only, no cost. Nothing was trained.

**What was checked.**

1. **Every save of every run again.** All 125 runs since the Car-Ramp study of 2026-12-28, 11,547 saves, in the training physics (PlayGrad's MuJoCo version) and in original Kinetix, by one script and one rule: `reference/score_saves.py`, result in [runs.csv](runs.csv). Policy without noise or pushes, normal start. Many of these had been scored in one physics only, or on a sample of saves.
2. The PPO comparison table against `ppo-comparison.json`: every number agrees. Those runs, the Cartpole study and round one of the hard levels were not scored again.
3. A second reader, without my notes, compared the summary with this journal.

**What was wrong.** The main tables hold: Car-Ramp's new seeds, Swing-Up, the sweep in the original, Hopper and Walker. Corrected where they stand:

- `tries-replay` learned Car-Ramp in the training physics on 1 of 4 seeds, not 2. Only a sample of the saves had been scored.
- `normal-starts-ppo-uncapped` won 8 training games, not none.
- 11 of the 18 runs on six levels never won a training game, not 10.
- Two starting times in "Result of the one fix" came from sampled saves: 10.7M and 7.3M in place of 11.3M and 7.9M.
- The level list said "not run" for our PPO on Car-Ramp and Swing-Up. It had been run.
- "The critic is where it breaks" was not shown. Next part.

**The critic.** Experiment 1 held each run's critic against what the *winner* earns from there. But a critic is trained to say what **its own** policy earns. `reference/critic_check.py` measures that: it puts a run's newest policy at moments of a winning run, lets it play on 20 times with its own noise and pushes, and averages the pay. Two winning runs (reference 4 and 9), last save of each run, training physics.
Mean over decisions 8 to 64, every 8, for each winning run. The average pay at one decision has a standard error of up to .19:

| Run | Learned? | Winner's pay minus critic (the old comparison) | Own policy's pay minus critic (the right one) |
|---|---|---|---|
| reference 5, 6M | no | .60, .57 | .25, .23 |
| reference 6, 6M | no | .43, .40 | .14, .18 |
| reference 11, 16M | no | .45, .39 | .18, .14 |
| own wins 4, 6M | no | .53, .54 | .26, .28 |
| window32 5 | no | .83, .81 | .07, .09 |
| mixed 4 | no | .80, .80 | .08, .11 |
| reference 6, 16M | yes | .27, .15 | -.03, -.06 |
| reference 10, 16M | yes | .38, .32 | -.06, -.02 |
| replay 6 | not by the rule | .28, .26 | -.11, -.07 |

- More than half of the old gap was a wrong comparison. In window32 5 and mixed 4 nearly all of it: their critics are right that their own policies earn next to nothing there.
- What is left in the first four rows is real: their critics are too low by about .15 to .3. In the runs that learned they are not. Whether this keeps them from learning or only goes with it is not known.
- At the start the critics of the first six rows say about 0 (-.04 to 0), and their policies do earn about 0 there (-.06 to .02, 0 to 4 wins of 20).

**What the failed runs lack.** `reference/first_push.py` forces full reverse for the first 0, 1, 2, 4 or 8 decisions, then leaves the car to the averaged policy. Last save, training physics, no noise.

| Runs | Win with |
|---|---|
| reference 2, 5, 6 at 6M, 11 at 16M | **8 forced decisions, not 4** |
| reference 1 (5M) | none of these |
| reference 4 and 7, own wins 5, 6, 7, replay 5 and 6 | none needed |
| own wins 4, replay 4 and 7, window32 (4 runs), mixed (4 runs), no pushes seeds 1 to 3 | none of these |

- So four of the five failed runs of the reference know the run-up, the jump and the landing. They stop backing up within the first quarter of a second.
- **Limits.** One start, one forced command, one save per run, not tested in original Kinetix. It shows what the policy lacks, not why training did not supply it.

**Records changed.** New: `findings.md` (the summary), `runs.csv`, `CLAUDE.md` (working rules for the next session), and the two scripts above. Older roadmap pages now point to the summary.

## 2026-12-30. The frozen setup on three levels

### Protocol, fixed before launch. The owner approved it on 2026-12-30, at most 1.35 USD

**Question.** `uncapped-noise-spread-tries` learned Car-Ramp on 3 of 4 new seeds. Its settings were partly chosen on Car-Ramp and Swing-Up. Does it learn other levels too, or was Car-Ramp a special case?

**What runs.** NablaPO on NablaEngine, arm `uncapped-noise-spread-tries`, unchanged: the training code is the same as at commit ec6a3da. Normal starts, no practice starts, random pushes in training. 3,900 updates (16.0M decisions).

| Level | Seeds | Known so far | What it tests |
|---|---|---|---|
| `l/car_launch` | 8, 9, 10 | Without pushes 0 of 3 in 6M. Paper's PPO 40% | **New level** |
| `l/rail` | 8, 9, 10 | Without pushes 0 of 3 in 6M. Paper's PPO 0% | **New level** |
| `l/h15_swing_up` | 8, 9, 10 | Without pushes 2 of 4 on new seeds, with pushes 3 of 3 on seeds used before, in 6M | New seeds only. The level helped choose the settings |

**What differs from earlier runs of the two new levels.** The pushes and 16M in place of 6M decisions. So a success does not say which of the two did it.

**Measure.** Every save, averaged policy, normal start, no pushes, no noise, by `reference/score_saves.py`. Learned: ten saves in a row win and the last ten all win. The training physics decides whether it learns. Original Kinetix is reported next to it and says whether it carries over. Also the training games won.

| Result, training physics | Reading |
|---|---|
| A new level is learned on 2 or 3 of 3 seeds | The setup carries to that level. Proposed next, not included: PPO there on the same physics |
| On 1 of 3 | A hint. More seeds before any claim |
| On none, but many training games won | It finds the win and does not learn it in 16M. Look at why, on CPU |
| On none, few or no training games won | Finding the win is still the obstacle there |
| Neither new level on 2 or more seeds | The Car-Ramp result does not extend to these levels. Say so in the findings |
| Swing-Up on 3 of 3 | With the pushes it is likely more reliable than without (2 of 4). Three seeds cannot prove it |

**Cost.** Seven containers: one per Car-Launch seed, and for Swing-Up and Rail one with seeds 8 and 9 and one with seed 10. Each has its own time limit, at most 1.22 USD together in the worst case, about .90 expected. Tried before launch: four updates of the arm on each level on the CPU, with a stand-in for the engine. A run cut off by its limit is reported as cut off and not repeated without the owner.

### Result: Swing-Up on three of three new seeds, neither new level on any

Commit a441b55. All nine runs completed 3,900 updates (16.0M decisions). Every save was played in both games: averaged policy, normal start, no pushes, no noise. 195 saves per run.

| Level | Seed | Training games won | Training physics: ten in a row from, wins, last ten | Original Kinetix: the same |
|---|---|---|---|---|
| Swing-Up | 8 | 59,758 of 91,496 | .08M, 194, 10 | .25M, 191, 10 |
| | 9 | 57,712 of 88,737 | .25M, 192, 10 | .33M, 147, 10 |
| | 10 | 42,752 of 82,627 | 4.5M, 140, 10 | 4.6M, 139, 10 |
| Rail | 8 | 387 of 67,731 | never, 0, 0 | never, 0, 0 |
| | 9 | 345 of 68,128 | never, 0, 0 | never, 0, 0 |
| | 10 | 286 of 68,141 | never, 0, 0 | never, 0, 0 |
| Car-Launch | 8 | 10 of 76,175 | never, 0, 0 | never, 0, 0 |
| | 9 | 19 of 76,403 | never, 0, 0 | never, 0, 0 |
| | 10 | 16 of 76,169 | never, 0, 0 | never, 0, 0 |

**By the table fixed before launch:**

- **Swing-Up 3 of 3:** likely more reliable with the pushes than without (2 of 4). Three seeds cannot prove it. Seeds 8 and 9 were so quick that their records were checked: the arm, the settings and the patched code are those of the earlier runs, only seed and length differ. PPO with the pushes was not run on this level.
- **Neither new level: the Car-Ramp result does not extend to Rail and Car-Launch,** within 16M decisions on three seeds each.
- **Rail finds the win and does not learn it.** Before the pushes it was never won in training. With them .4 to .6% of the games are won, and that share does not grow from the first tenth of training to the last.
- **Car-Launch hardly finds it:** .01 to .02% of the games.

**Why, on CPU** (`reference/take_over.py`, last save, training physics). The hand-written controller plays its win, and the trained policy takes over at 12 moments.

| Level | The scripted win | The policy alone, from the normal start | From where the policy finishes it, no noise |
|---|---|---|---|
| Rail | 140 decisions. The distance falls from 1.22 to .73, rises to 1.66 at decision 101, then falls to the goal | Runs out of time. Its nearest is .71 on all three seeds, exactly that of the policy before training | From decision 113 on, not from 101. The untrained policy only from 139 |
| Car-Launch | 85 decisions. A jump over a gap with a somersault, timed to one decision. The distance first rises from 2.86 to 3.23 | Runs out of time on the near side. Nearest 2.40 to 2.58 | Seeds 8 and 10 from none, seed 9 from decision 68 and 84 only |

- **On Rail the learner has learned the end of the win and nothing before it.** To win it must leave the spot at .73 and move away for about 90 decisions. It never does.
- This is the same picture as in the failed Car-Ramp runs, and larger: there 8 decisions were missing, here about 100. It fits the working explanation (the reward pays for getting nearer) and does not prove it.
- On Car-Launch hardly any wins are there to learn from, and the way to win needs exact timing.
- **Limits.** One scripted way of winning per level. A policy that would win in another way looks worse here than it is. Only the last save was checked.
