# What the simulation checks establish

Use this page when deciding whether a discrepancy warrants a change to the engine or the game adapter. Start with the smallest check that separates a difference in game rules from a difference in motion.

## Which engine ran?

- **Training and transfer.** The [release checkout](../../scripts/engine-release-source.sh) uses NablaEngine 1.0.5 at `8050a65`. Its upstream forest quick suite passed five checks on L4. Only the G0 gradient check was gated. Use stock physics as the control for [transfer comparisons](transfer.md).
- **Coverage and sensitivity probes.** The separate candidate 1.1.0 build ran all 74 Kinetix layouts on L4, including both batch orders, forward and reverse calls and 666 RGB frames. The [device probe](../../scripts/families_gpu.py) exercises controls and rendering. Passing it says nothing about how often a trained policy wins.
- **CPU development.** The [runtime](../../playgrad/runtime.py) supported 90 playable tasks and 900 restored snapshots across suites. CPU MuJoCo and the optional JAX planar constraint solver support local investigation. Keep their results separate from native GPU training. The [level training smoke test](../../scripts/level_epoch.py) completed one small PPO epoch on each of 74 named scenes. In full episodes the CPU and original simulators agreed on 71/74 terminal classes, yet the actors won only one scene in MuJoCo and three in original Kinetix.

## Check the game contract before the solver

1. **Reset and controls.** Start with the [shared scene loader](../../playgrad/levels.py) and [continuous control interface](../../playgrad/official_bridge.py). All three symbolic modes matched at the H4 thrust, Wheel, Arm and Lorry resets tested. Preserve automatic motor flags, inactive channels and native control bounds. In the continuous interface zero thrust means off. Historical one-output policies mapped zero to half thrust.
2. **Scoring at a fixed state.** The [original Kinetix tape evaluator](../../reference/kinetix_tape.py) received device poses and contact masks for 19,646 decisions. Maximum absolute reward error was 1.20 × 10⁻⁷ or less, with zero maximum error across the eleven entity fields. This checks what the games do with the same physical inputs. Independent trajectories can still diverge.
3. **Episode boundaries.** Seven [H4 interface probes](../../scripts/official_bridge.py) included simultaneous goal and hazard, goal on the last tick and a timeout with positive progress. Simultaneous contact gave −1, the goal at the limit gave +1, and progress alone did not win. Use the first event within a decision. Suppress initial distance shaping while the distance sentinel is unset. Save the reached state before any reset. Original PPO cuts bootstrap at done. NablaPO distinguishes truncation from termination.
4. **Differentiation.** Upstream Kinetix stops gradients on returned state and observations. The bridge's explicit live state path permits multistep derivatives while retaining the forward rules. Compare slopes on smooth branches and count event, clipping and contact changes separately. A hard event label has no useful pathwise derivative.
5. **Feedback.** Compare [fixed command replay](../../scripts/transfer_drift.py) with [closed-loop deployment](../../scripts/family_feedback.py). A mismatch on a fixed tape can occur without policy involvement. A feedback win can survive substantial trajectory divergence. The portable [NumPy inference path](../../scripts/transfer_infer.py) reproduced 14,814 recorded commands across 104 policy–layout episodes. That isolates inference from stepping.

## Gradient checks that are easy to misread

The short candidate probe passed on 72/74 levels and 128/130 active bindings. The separate [window study](../../scripts/windows.py) used 100 control directions per named binding. Each binding needed 95% agreement over all directions, 95% sign agreement on strong stable slopes and some nonzero response. Stable references required two adjacent finite-difference scales. The [report generator](../../scripts/window_report.py) aggregates the observations.

| Decisions | Velocity bindings passing / 130 | Native score bindings passing / 130 |
|---:|---:|---:|
| 1 | 120 | 0 |
| 4 | 88 | 80 |
| 8 | 62 | 60 |
| 16 | 39 | 41 |

The first score was flat while the distance sentinel cleared. At eight decisions, 9,011 of 9,015 stable score references agreed out of 13,000 directions tested. Reporting only agreement among stable references hides how often a stable comparison was unavailable. Reused directions and related layouts also limit independence. Swimmer and Thrustshoot reached solver iteration limits in the longer tests.

**HalfCheetah is a useful regression case.** A CPU two-box fixture reproduced a missing shallow foot contact before the solver ran. On the candidate GPU backend, switching to the engine's [box primitive](../../scripts/box_windows.py) increased first-decision velocity agreement with each backend's own finite differences from 38/400 to 400/400. Against independent CPU slopes the change was 359/400 to 400/400. At eight decisions the revised model still passed zero of four velocity binding checks. Keep this opt-in experiment separate from the stock training results.

## Other work to reuse

- Player-1 replay matched 384 command sequences spanning 6,108 decisions. The [input checks](../../scripts/player_inputs.py) matched all 393 valid projections and 118 exception types and first lines on the default path. The optional SDK-free path retained six exception-class differences.
- A single shared RGB controller achieved 100/100 original and 99/100 port wins on H4, then 0/100 on a new Mistline layout. After 1,000 adaptation decisions per condition the pretrained controller won 17/32 fresh episodes and scratch won 0/32. This single-seed result leaves the benefit of matched pretraining unresolved.
- The state-branching experiment reduced prediction error with paired actions. Both conditions and a simple impulse rule achieved the same 66.7% crossing rate. Evaluate gameplay directly when changing the loss.

The [release checks](../../playgrad/release.py) still require independent motion and long-play validation, contact sensitivity, visual inspection and held-out comparisons. The [research checklist](../../GOAL.md) prioritizes stable policy transfer.
