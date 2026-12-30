# When a winning policy stops winning

> Written before 2026-12-28. **Superseded for Cartpole:** NablaPO acts on exact inputs and trains on rounded copies, and removing that ends the permanent loss ([findings](../findings.md), point 1). The analysis planned below was done for Cartpole only and did not explain the loss.

**Cartpole lost the solution on both simulators.** On Walker, three of four losses between adjacent saved policies in original Kinetix still had a win on the training simulator. Treat these as separate problems. This study used deterministic exponential moving average (EMA) policies, one training seed and the same authored reset per game.

## Seven losses worth investigating

The [original-game replay](../../reports/official/families/retention/replay.py) covered Cartpole, Wheel, Arm, Walker, HalfCheetah, Hopper and the corrected H4 disk scene. All 146 unmodified episodes, including initialization, reproduced the archived events, lengths, returns and trajectory hashes. Another 316 episodes mixed saved networks and normalizers for diagnosis. Exclude those hybrids from policy scores.

Of 61 original wins with another checkpoint available, 54 won again. The remaining seven are listed below. Each row starts with a goal in Jax2D. The last column is the in-sample critic fit from the last logged iteration **before the winning save**.

| Game | Winning → next update | Next Jax2D event | Next stock NablaEngine event | Fit |
|---|---:|---|---|---:|
| Arm | 9,760 → 10,980 | timeout | timeout | 0.913 |
| Cartpole | 1,220 → 2,440 | hazard | hazard | 0.962 |
| Walker | 1,220 → 2,440 | hazard | goal | 0.892 |
| Walker | 4,880 → 6,100 | timeout | goal | 0.979 |
| Walker | 13,420 → 14,640 | timeout | goal | 0.932 |
| Walker | 17,080 → 18,300 | hazard | hazard | 0.982 |
| Wheel | 7,320 → 8,540 | timeout | timeout | 0.999 |

The [log analysis](../../reports/official/families/retention/signals.py) found a negative last sampled mean reward and estimated return before only one of these seven wins, Cartpole. None of the 54 retained wins had that pattern. All seven had positive post-fit scores. These are correlated comparisons within runs. They cannot validate early stopping or establish that critic predictions were accurate on new states.

## Cartpole in detail

The policy has six outputs. Only channel 0 drives the two wheels. The tip must touch the elevated goal and avoid the floor. The [motion audit](../../reports/official/families/cartpole/motion/audit.py) compares independent feedback episodes. Parentheses give the decision and undiscounted game return.

| EMA update | NablaEngine | Original Kinetix |
|---:|---|---|
| 1,220 | goal (68, +1.3411) | goal (75, +1.3411) |
| 2,440 | floor (39, −0.9240) | floor (32, −0.8912) |
| 24,414, scheduled final | floor (26, −1.0487) | floor (24, −1.0332) |

In Jax2D, the first two policies had identical wheel command signs and contact-presence flags over all 32 shared decisions. The magnitudes differed. By decision 16, the winning controller had eased off to +0.010 and the pole leaned 7.3°. The later controller had held +1 for ten decisions and the pole leaned 37.9°. Both reversed direction at decision 17. A binary contact flag cannot identify which surfaces touched or with what force.

### Interventions already tested

- **Fixed observations.** On the 68 states of the winning NablaEngine episode, the later policy commanded a bound on 49 states, up from 24. Both the network and the observation statistics changed the commands. The [inference audit](../../reports/official/families/cartpole/metrics/audit.py) recomputed the saved policies' commands within 0.00000215.
- **Closed-loop component swaps.** Only the winning combination of network, mean and variance won among the eight combinations in Jax2D. Replacing only the mean, variance or network with the later component produced a floor hit at decision 47, 63 or 21 respectively. On Wheel and Arm the earlier network still won with later statistics at the first loss. Freezing normalization alone has no demonstrated general benefit.
- **Controller handoffs.** [Single-command substitutions](../../reports/official/families/retention/branch.py) changed neither outcome in 107 trials. In 109 prefix handoffs, the winning controller recovered after up to eight opening decisions by the losing one. In the opposite direction the winner had to control at least 42 opening decisions for the later controller to finish successfully.

### What the training log can tell us

Save 1,220 precedes iteration 1,220. Its log row already includes the next 4,096 decisions. Use log index 1,200 for the latest sample before this save. All 1,161 sampled rows from 1,200 through 24,400 showed negative reward and estimated return. The nominal EMA policy still won at 1,220. The live actor explored noisy ongoing states while the deterministic evaluation repeated one start 128 times.

In this target-regression configuration, `grad_norm` records a regression loss. It cannot diagnose exploding gradients. Neither an intermediate critic nor an intermediate actor exists between the two saves. The final critic cannot tell us how the earlier critic valued those states. See the [earlier H4 experiments](../../CRITIC_PLAN.md) for a distinct task and learner configuration.

## Next analysis

1. Use the saved reward arrays for the four priority games. Pair by run, update and actor hash. Check the undiscounted sum against the recorded episode score, including the first terminal reward. Keep hazards, timeouts and goals distinct.
2. From each decision, compare the first eight rewards discounted at the release factor 0.99 with the discounted sum through the end of the same episode. Keep the remaining discounted tail separate. Label timeouts as censored. A finite recorded return excludes the learner's bootstrap. Exclude reset rewards. Check short episodes, terminal boundaries and a zero-reward prefix with synthetic tests.
3. For adjacent saves, report whether the short and complete returns rank the two policies the same way at reset. Summarize by simulator, by retained versus lost win, and by whether the training engine also failed. Include controls from HalfCheetah and unsuccessful Hopper episodes. Compare later states only with explicit state matching or a common prefix.
4. If the measurements still leave the update unexplained, specify what a new run must capture. Include live and EMA actors, critic, normalizers, optimizer and replay state, true gradient norms and separate reward and bootstrap contributions. Validate that checkpoint capture preserves training behavior before paying for a rerun.

The first deliverable is a paired table with test cases and an interpretation of disagreements. A ranking disagreement alone cannot explain the sign of a policy update. The archived trajectories are deterministic evaluations, while training used noisy windows and critic estimates.

## Inputs and verification

The public checkout contains the [original evaluator](../../reference/official_bridge_policy.py), [training-side feedback code](../../scripts/family_feedback.py) and [pairing checks](../../scripts/family_report.py). For example, the two decision tapes at the first Cartpole win are `reports/modal/transfer-cartpole-001/feedback/001220.npz` and `reports/official/results/transfer-cartpole-001/001220/native.npz`. The four paired summaries are `reports/official/results/transfer-{cartpole,halfcheetah,hopper,walker}-001/transfer-gap.json`. Request existing experiment data before attempting a reconstruction.

The following checks require the full seven-game archive, including the original retention JSON, receipts, logs, checkpoints and the pinned upstream sources. The Cartpole subset alone is insufficient. Run from the repository root after the [Linux setup](../../README.md#start-in-a-linux-container).

```sh
docker compose -f compose.yaml -f scripts/player_matrix.compose.yaml run --rm -T dev sh -ec '
  export PYTHONPATH=/work:/work/upstream/Kinetix:/work/upstream/NablaPO/src
  folder=reports/official/families/retention
  python "$folder/signals.py" --check
  .venv-kinetix/bin/python "$folder/test_retention.py"
'
```

These checks verify stored evidence and the intervention logic. For new replays, work on a copy. The replay and branch scripts write results alongside their source.
