# PlayGrad research plan

> **Written before 2026-12-28. The current state is in [docs/findings.md](docs/findings.md).** The question and the experimental design below still hold. The "current finding" and the order of work do not: Hopper is now won on every seed trained with exact copies,
> the cause of the Cartpole loss is found, and new seeds, a first test of slightly different starts and the PPO comparison at equal decisions are done for the four priority games.

**Can a policy learn with NablaEngine and NablaPO, then solve the same game unchanged in original Kinetix?** Freeze the actor and observation statistics. At every decision, feed it the observations of the simulator it is currently controlling. Report both outcomes on the same initial layout. A recorded sequence of successful actions answers a different question.

**Current finding.** This worked on particular authored starts. HalfCheetah transferred at all 17 trained saves observed before the run stopped. Cartpole succeeded once and deteriorated on both simulators. Walker sometimes lost a win only after transfer. Hopper has a scripted solution in each simulator but no learned win in the tested runs. The next question is which changes during training make a solution persist.

## Read before scheduling work

| Question | Evidence and consequences |
|---|---|
| Can we reproduce independent reference scores? | [Kinetix generalists and ten NablaPO control tasks](docs/research/baselines.md) |
| What changed when we swapped physics or the optimizer? | [PPO, NablaPO, transfer and control experiments](docs/research/transfer.md) |
| Why did a winning policy get worse? | [Seven losses, controller swaps and the next analysis](docs/research/retention.md) |
| Did the critic cause the earlier H4 collapse? | [Historical critic and reward experiments](CRITIC_PLAN.md) |
| What do the simulation and gradient tests establish? | [Implementation evidence and limits](docs/research/engineering.md) |

These summaries describe the research behind [source revision 702c997](https://github.com/Glavin001/PlayGrad/tree/702c9971e5678034ff743a0867e1faf3f44b3c13). The source checkout contains analysis code. Archived policies, trajectories, billing records and experiment logs are separate. Follow the [clean checkout instructions](README.md#start-in-a-linux-container) for checks that need none of those files.

## Work in priority order

1. **Explain the losses with existing evidence.** Start with the [paired return analysis](docs/research/retention.md#next-analysis). Separate deterioration in both simulators from a loss confined to original Kinetix. Include retained wins as controls. Keep the original scores fixed. An informative negative finding is a valid result.
2. **Close only the observation gaps that matter.** The Cartpole archive skips 1,219 intermediate updates between success and failure. If replay cannot answer a question about the update, first test observation and checkpoint capture against uninterrupted training. Keep the released optimizer, architecture, update cadence and reset schedule fixed. Compare live and averaged policies on identical observations. Save paired critic and normalization state so future contributors can measure the actual update.
3. **Test persistence and transfer independently.** Prioritize Cartpole, Hopper, Walker and HalfCheetah. Resolve unfinished schedules and distinguish the last available save from a scheduled final. Predeclare training-side selection and evaluation resets. Repeat with independent seeds and untouched starts before expanding to other games. Establish a learned Hopper win on its training engine before interpreting its transfer gap.
4. **Close reproduction gaps separately.** Full upstream Kinetix training, the complete PPO schedules, independent paper seed distributions and sparse DMC Cartpole remain open. Resolve protocol and resource gaps before repeating runs. Preserve the public recipe as a control if a paper variant becomes available.

## Experimental design

| Comparison | Change | Keep fixed |
|---|---|---|
| A · Independent controls | Run released NablaPO on DMC and Brax tasks | Original benchmark evaluator and task-specific source recipe |
| B · Original game | Run upstream Kinetix PPO on Jax2D | Documented protocol, plus a separately labelled matched flat, continuous control |
| B → C · Simulator | Run that matched PPO with stock NablaEngine | PPO, initial parameters, layout, controls, observations, reward and scoring |
| C → D · Learner | Train with release NablaPO on the same engine and task | Game contract and independent original evaluation. Document learner-specific differences |

Keep native collisions, joints and differentiation in the primary experiment. The additional JAX constraint solver is a diagnostic. Compare viable solutions and gameplay across simulators. Differences in trajectory alone cannot tell us which simulator is more realistic. These experiments give no evidence of physical-world transfer.

Use [source pins](locks/sources.txt) and record the resolved settings, overrides and upstream version for every experiment. The historical small networks, surrogate rewards and custom schedules addressed earlier questions. Keep them out of the paper comparisons. Preserve the original Kinetix rules, including first-event scoring and the distinction between hazard and timeout. Give neither policy privileged observations. Separate continuous derivatives from changes in discrete contacts.

## What counts as completion

- [x] Test the released generalists, establish independent seed-zero benchmark scores, and check the continuous interface against original Kinetix.
- [x] Compare matched PPO training prefixes on all four priority tasks. Score frozen NablaPO snapshots on both simulators. Record failures alongside wins.
- [x] Verify the saved episodes and test component swaps, command substitutions and handoffs around the Cartpole loss.
- [ ] Explain which losses are visible in short and complete returns. State which causal claims need new measurements.
- [ ] Complete the remaining baseline and transfer schedules with independent seeds and held-out evaluation. Report final and selected checkpoints separately, including unsuccessful attempts.
- [ ] Compare at equal decisions and at a prespecified sustained success level. Record both simulators' hard outcomes, returns, effort, uncertainty, compile and training times, evaluation overhead and actual cost. Mark unreached thresholds explicitly. Separate throughput from sample efficiency.

Start with local Linux CPU checks. Before any paid work, identify the unanswered question, missing evidence, expected cost and applicable authorization. This document grants no compute budget. A checkout without the historical ledger cannot establish remaining funds. When evidence or resources are missing, record what would resolve the gap and preserve the last verified result.
