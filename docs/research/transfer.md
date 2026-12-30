# Which Kinetix solutions transferred?

> Written before 2026-12-28, one training seed, learner with the rounding fault. **Superseded:** the NablaPO results on the four priority games. With exact copies Hopper is won too, and wins are kept ([findings](../findings.md), points 1 and 2). Cartpole was played at gravity 9.81.

**HalfCheetah gave the clearest evidence of transfer.** The untrained controller timed out in both simulators. Every saved trained NablaPO controller reached the goal in both, despite frequent contact differences. Walker sometimes lost a win when the simulator changed. Cartpole lost its win during training in both simulators. Hopper never produced a learned win in either.

These observations come from one training seed (0) and one authored start per game. They establish specific examples of simulator-to-simulator transfer. They leave generalization, physical accuracy and optimizer ranking open.

## What counted as a win

Train with stock NablaEngine 1.0.5. Freeze each actor, including its observation normalization and action mapping. Start both deployments from the same scene. Each actor chooses a fresh action using **its own simulator's current observation**. Score the first episode with the original Kinetix rules. Count a goal using the success event, since dense progress can produce a positive return even on a timeout. Preserve the first terminal substep, hazard priority on simultaneous contact, and the distinction between a terminal event and a time limit.

The [task adapter](../../playgrad/official_bridge.py) exposes the reached state before reset for bootstrapping and allows gradients through the returned state across decisions. Original Kinetix stops these gradients. Keep the [original evaluator](../../reference/official_bridge_policy.py) independent. Replaying fixed commands can isolate physical divergence, but only feedback tests whether a frozen controller still solves the game.

## NablaPO trained on NablaEngine

The release learner used 512 environments and eight decisions per update. For each run the selected checkpoint was the earliest maximum nominal return on the training simulator. Selection used no original-game scores. Report the scheduled final actor independently. Two L40S runs timed out before update 24,414 (99,999,744 decisions). Their last saved exponential moving average (EMA) actors were at update 20,740 (84,951,040 decisions).

All pairs below list **NablaEngine / original Jax2D**. Returns are undiscounted episode scores. The [paired evaluation](../../scripts/family_report.py) and [summary](../../scripts/transfer_summary.py) cover 80 checkpoint pairs including initialization.

| Level | Selected update | Selected outcomes | Selected returns | Endpoint | Endpoint outcomes |
|---|---:|---|---|---|---|
| `l/h4_cartpole` | 1,220 | goal / goal | 1.3411 / 1.3411 | Final | hazard / hazard |
| `l/mjc_half_cheetah` | 3,660 | goal / goal | 1.3891 / 1.3825 | Last available | goal / goal |
| `l/mjc_walker` | 15,860 | goal / goal | 1.4280 / 1.4247 | Last available | goal / timeout |
| `l/mjc_hopper` | 3,660 | timeout / timeout | −0.0078 / −0.0110 | Final | hazard / timeout |

The following counts exclude initialization. Adjacent checkpoints are correlated. A streak covers saved actors only.

| Game | Both won | NablaEngine only | Jax2D only | Neither won | Longest joint win streak |
|---|---:|---:|---:|---:|---:|
| Cartpole | 1 | 0 | 0 | 20 | 1 |
| HalfCheetah | 17 | 0 | 0 | 0 | 17 |
| Walker | 10 | 5 | 1 | 1 | 6 |
| Hopper | 0 | 0 | 0 | 21 | 0 |

Three games first won in both simulators at the first saved trained actor, update 1,220 (4,997,120 decisions). The exact first successful update is unknown. For HalfCheetah the [contact audit](../../scripts/family_contacts.py) found agreement on the presence of any eligible contact on 78.2% of 1,188 shared decisions including initialization. The measure ignores contact identities and forces. Optimizing that metric alone could miss the successful behavior.

## PPO with the simulator changed

The [matched PPO control](../../scripts/kinetix_family_ppo.py) used Kinetix's flat symbolic network, continuous controls, and the authored progress coefficient. The separate upstream entity transformer uses multi-discrete actions and different reward scaling. Only the matched profile enters this table.

On Cartpole the upstream profile used 786,369 parameters and progress scale 0.2. The matched profile used 253,069 parameters and scale 0.1. Both completed a full first update on CPU, restored actors and scored 0/20 before and after. The [reference adapter](../../reference/kinetix_family_ppo.py) supplies the missing per-control entropy diagnostic for the Gaussian policy. Preserve the upstream joint entropy and likelihood in the loss.

Each pair began from identical weights with the same PPO settings on an L4. Each update collected 2,048 × 64 decisions. At the last common update, 256 (33,554,432 decisions), the [comparison](../../scripts/ppo_comparison.py) scored 20 stochastic first episodes per actor **in original Jax2D** with evaluation seed 1. Each column identifies the training simulator.

| Game | Jax2D wins | NablaEngine wins | Jax2D update time | NablaEngine update time |
|---|---:|---:|---:|---:|
| Cartpole | 20/20 | 20/20 | 364.98 s | 66.33 s |
| HalfCheetah | 20/20 | 20/20 | 372.58 s | 94.39 s |
| Walker | 20/20 | 0/20 | 367.39 s | 93.54 s |
| Hopper | 0/20 | 0/20 | 362.79 s | 91.46 s |

Times sum synchronized rollout and optimization calls through the common cutoff. They exclude compilation, checkpointing and evaluation. The 3.93–5.50× ratios include the adapter and JAX version change from 0.9.0 to 0.12.0.1. Walker trained with NablaEngine first reached 20/20 at 50,331,648 decisions, three times the first observed Jax2D training milestone. Compare time and decisions separately.

The original training runs reached 256 updates and the native runs reached 762. All are partial relative to the 81,920-update recipe. These stochastic PPO attempts and deterministic NablaPO checkpoints differ in hardware, learner, evaluation and budget. A direct comparison of win fractions would confound these differences.

Walker illustrates the difference between decision and time budgets. Its first observed 20/20 took 187.45 trainer seconds with Jax2D and 145.32 with NablaEngine, despite needing more decisions in the latter case. At the recorded L4 rate these intervals cost an estimated $0.0551 and $0.0427 respectively. Both jobs continued beyond those checkpoints. These estimates exclude startup and postflight and do not measure total billed cost or sustained success.

## Findings to reuse before requesting more compute

- **Hopper is solvable.** Separate open-loop controls reached the goal at decision 113 in Jax2D and 99 in NablaEngine. Exchanging the scripts caused hazards at 38 in NablaEngine and 35 in Jax2D. Among 21 trained EMA actors Jax2D recorded ten hazards and eleven timeouts. The best torso x was 1.621 against a goal beginning at 4.68. Check forward progress and floor avoidance with the [Hopper audit](../../reports/official/families/hopper/audit.py). The easy variant changes the floor from hazardous to neutral.
- **Walker needs paired replay.** Four of its five lost wins became timeouts. An H200 attempt with the same configuration completed about 5% fewer updates per second after warmup than the L40S attempt and also timed out. Its 14/16 trained wins in Jax2D lack matched training-engine replays and are excluded above. A single hardware comparison cannot predict performance on other allocations.
- **H4 thrust is distinct from Cartpole.** On `s/h4_thrust_aim`, a [free-disk boundary correction](../../playgrad/boundary.py) reduced feedback event disagreements from 5/22 to 0/22 in an L4 replay of the same archived actors. Both versions still ended on a hazard for the last actor. The original stock L4 training run won 7/21 trained snapshots in Jax2D. In [separate L40S training runs](../../scripts/h4_hardware.py), stock won 20/21 and corrected won 21/21 trained snapshots in original Kinetix. Both final actors won. This weakens the case for attributing the training improvement solely to contact handling. Extending the correction to the motorized wheel worsened fixed-command completion.
- **Wheel and Arm need stronger final policies.** In [joint replay](../../scripts/joint_report.py), stock feedback matched 43/44 original terminal outcomes including shared failures and initialization. Original wins were 5/22 on Wheel and 8/22 on Arm. Both final actors timed out. A Jax2D-derived constraint solver raised agreement to 44/44 without training any new policy. Keep it diagnostic. Stock native collisions, joints and differentiation remain the primary experiment.
- **Level transfer asks a separate question.** Six final specialists won 17/98 compatible non-training policy–level pairs. Twelve wins involved no active control in common with the training scene. Only four wins survived [masking unused source channels](../../reference/command_ablation.py). For `l/h16_thruster_goal`, the [reachability bound](../../reference/large_reach.py) places maximum thrust acceleration below gravity with no reachable side wall before the hazard from the authored reset. Use this scene for interface coverage.

## Reusing the evidence

The linked analysis code is public. The checkpoint arrays, original rollouts and training logs are separate research artifacts. For the four primary runs, look for `transfer-{cartpole,halfcheetah,walker,hopper}-001` under both `reports/modal/` and `reports/official/results/`. The matched PPO pairs use `kinetix-jax2d-prefix-` and `kinetix-ppo-prefix-` with suffixes 001 (Cartpole), 002 (Hopper), 003 (Walker) and 004 (HalfCheetah). Check actor hashes, normalizers, evaluator settings and terminal classifications before recomputing any comparison. A missing archive in a clean checkout is no evidence that a run has never been performed.
