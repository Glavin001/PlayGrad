# H4 thrust aim investigations

Start with the [current goals](GOAL.md) and [Cartpole retention study](docs/research/retention.md). These earlier H4 experiments used custom small networks and short schedules. They explain why we keep official recipes intact and have paused custom tuning. The evidence below concerns `s/h4_thrust_aim`, a different game from Cartpole. The analysis programs are public. Replaying historical checkpoints requires the separate research archives.

## Why the first PPO comparison was inconclusive

The first PPO pilot went from 8/33 to 0/33 wins. Three checks changed our interpretation.

- **Reward ranking.** A [MuJoCo sweep](scripts/thrust_sweep.py) tested 41 constant thrusts on each of 33 development starts. Maximizing discounted alignment selected a timeout on every start. Maximizing native score selected a win on every start, including the five closest gaps. On the canonical level, 20% thrust won in 26 decisions and earned 20.72 alignment points. A 40% timeout earned 70.56. Use original game rewards and report hard outcomes separately.
- **State coverage.** The [PPO audit](scripts/ppo_audit.py) found agreement between restored JAX and exported NumPy actors. The final policy saturated all 33 fresh starts even though no sampled control saturated during collection. The last window ended with 29 of 32 worlds timing out. Their fresh starts saw no further collection. Independent likelihood, advantage, loss and mean-gradient checks agreed within 0.000002 on the tested data.
- **Restarts.** Midpoint restores gave NablaPO and SHAC fresh worlds while PPO resumed live states. Compare uninterrupted trials with matched reset pools. Test restoration separately. The compact PPO and upstream Kinetix PPO also differ in timeout handling and normalization.

## What the native-reward replay established

The seed-92 NablaPO pilot fell from 26/32 fresh Jax2D wins at update 128 to zero at 160. No decisions in updates 153–160 came from the first 26 episode steps. The instrumented rerun diverged despite the same seed. It won 32/32 at update 130, then zero at 140. Its intermediate critics describe that rerun alone.

| Check | Finding |
|---|---|
| [Critic wiring](scripts/h4_critic_wiring.py) | Across 65,536 decisions, terminal, timeout and reset masks agreed with recorded events and ages. Independent targets agreed within 1.37 × 10⁻⁷. True terminals stop the return. Timeouts bootstrap from the pre-reset state. Neither boundary propagates the next episode's reward. |
| [Value accuracy](scripts/h4_critic_eval.py) | With 24 matched fresh gaps and 32 noisy continuations per gap in original Kinetix, mean predicted value rose from 0.115 to 0.355 between updates 128 and 140. Mean discounted episode return fell from 0.953 to 0.225. Goals fell from 653/768 to 0/768. In-sample critic fit exceeded 0.99 at both saves. |
| [Numerical precision](scripts/precision_audit.py) | On 18 frozen batches, raw derivatives agreed with centered differences on 981/2,076 common stable entries with TF32 allowed and 2,076/2,076 with only the critic switched to FP32. This resolves the numerical discrepancy on these branches. Learning stability and derivatives across contact switches remain separate questions. |
| [Actual update direction](scripts/critic_historical.py) | All 16 recorded action gradients for updates 129–144 were reproduced exactly. One-step alternatives reusing Adam state and sampling keys won 240/512 with the original gradient and 237/512 with the critic readout zeroed. Both lost six wins at update 136. The bootstrap helped some steps and hurt others. These paired branches overlap and were never chained into training. |

The [checkpoint audit](scripts/h4_dense_audit.py) found that the pinned target-regression path logs mean regression loss as `grad_norm`. Measure action derivatives and optimizer parameter gradients separately. At seed 93, update 34, every collected raw action exceeded the bounds. Regression toward the bounds changed the network even though the targets moved no further than clipping. A tiny action gradient can coexist with a large policy change.

## Follow-ups already tried

The [per-update comparison](scripts/dense_summary.py) used seeds 92–94, 65,536 decisions per run and the same 32 development starts in Jax2D. The table shows mean wins across three seeds. Each peak is the earliest maximum including initialization. Finals use update 256 regardless of performance.

| Exploratory method | Peak / 32 | Final / 32 |
|---|---:|---:|
| NablaPO at target regression rate 0.003 | 25.33 | 11.33 |
| NablaPO at 0.0006 | 16.33 | 4.00 |
| PPO | 14.33 | 0.00 |
| SHAC | 10.67 | 2.33 |

Reducing the rate reduced peak thrust changes but failed to improve the mean final result. A [conservative acceptance test](scripts/h4_accept.py) accepted two of 16 isolated steps and gained just three wins over keeping every pre-update policy across 512 paired checks. [Complete-episode REINFORCE](scripts/h4_reinforce.py) at seed 92 moved from 8/32 to 7/32 after one update and stayed there for the remaining 14. Zeroing an eight-step bootstrap discards later rewards and answers a different question.

These development results establish neither a universal optimizer ranking nor a single cause of failure. Before attributing another loss to the critic, check whether it occurred in both simulators, preserve the actor and its observation statistics together, and compare predicted changes with complete native returns on matched states. Keep confirmation cases out of model selection.
