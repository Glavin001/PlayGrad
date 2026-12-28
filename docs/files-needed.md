# Missing uncommitted files

## Still wanted

`transfer-cartpole-001` and the research documents have arrived. The planned return analysis in
[retention.md](research/retention.md#next-analysis) still needs, for `transfer-walker-001`, `transfer-halfcheetah-001`
and `transfer-hopper-001`:

- `reports/modal/<job>/feedback/`
- `reports/official/results/<job>/`

Everything below is the original list. It is optional.

## Fetch these first

None of these block the stability study. `.gitignore` excludes them, so a fresh clone does not have them. Paths are
relative to the old checkout. This repository is public, so send them another way. Leave out credentials: no
`modal.toml`, `.env`, `.netrc` or API keys.

| Priority | Path | Why |
|---|---|---|
| 1 | `reports/modal/transfer-cartpole-001/` | The run that won at update 1,220 and failed at 2,440. Its config, log and checkpoints would show why that win did not reproduce |
| 1 | `reports/official/results/transfer-cartpole-001/` | Its scores in original Kinetix |
| 2 | `runs/modal-ledger/`, `reports/modal/billing.json`, `reports/phase2.md` | Real record of the earlier spend, now only an estimate |
| 3 | `reports/modal/transfer-{walker,halfcheetah,hopper}-001/` and the same names under `reports/official/results/` | Existing NablaPO baselines, so they need not be paid for again |
| 3 | `reports/modal/kinetix-ppo-*/`, `reports/official/families/ppo/` | Existing Jax2D PPO results for the comparison table |
| 3 | `reports/modal/bench-*/`, `reports/official/families/bench/` | Existing DMC and Brax results for the comparison table |
| 4 | `reports/official/families/retention/`, `reports/modal/critic-replay-001/`, `reports/critic-audit/` | Earlier normalization swap and critic diagnostics |

The paths come from the committed scripts that read them. If one does not exist, skip it.

## Complete list

Every ignored path that the committed scripts name and that a fresh clone lacks. Extracted from the code, so some may
be output names that no longer exist. Copying all of `reports/`, all of `fixtures/` and `runs/modal-ledger/` covers
everything below. The rest of `runs/` is caches and scratch output that can be rebuilt.

```text
reports/acceptance
reports/arm-diagnostic
reports/compiled-models.json
reports/coverage
reports/critic-audit
reports/critic-free
reports/critic-historical
reports/critic.html
reports/dense-audit
reports/dense/family-summary.json
reports/dense/selection
reports/device
reports/diagnosis-free-flight.json
reports/diagnosis-joints.json
reports/diagnosis-motion.json
reports/families.json
reports/family-adapter.json
reports/half-cheetah
reports/kinetix-camera
reports/kinetix-tape
reports/kinetix-tape.json
reports/kinetix_fidelity.json
reports/kinetix_matrix.json
reports/kinetix_matrix_long.json
reports/kinetix_matrix_repro.json
reports/kinetix_sfl.json
reports/kinetix_sfl_contacts_only.json
reports/kinetix_sfl_original.json
reports/kinetix_sfl_prefix.json
reports/level-epochs
reports/levels.json
reports/mistline
reports/mistline-adaptation
reports/modal/bench-cheetah-001
reports/modal/bench-sparse-001
reports/modal/bench-swingup-001
reports/modal/billing.json
reports/modal/critic-replay-001
reports/modal/dense-nablapo-93
reports/modal/dense-nablapo-94
reports/modal/families-probe-001
reports/modal/families-probe-002
reports/modal/families-tape-001
reports/modal/h4-boundary-001
reports/modal/h4-control-002
reports/modal/h4-control-003
reports/modal/h4-nablapo-001
reports/modal/h4-ppo-001
reports/modal/h4-shac-001
reports/modal/hopper-replay-001
reports/modal/joint-arm-001
reports/modal/joint-wheel-001
reports/modal/kinetix-check-01
reports/modal/kinetix-check-07
reports/modal/kinetix-check-fd
reports/modal/kinetix-jax2d-prefix-001
reports/modal/kinetix-ppo-first-002
reports/modal/kinetix-ppo-prefix-001
reports/modal/kinetix-ppo-score-001
reports/modal/native-nablapo-001
reports/modal/transfer-arm-001
reports/modal/transfer-cartpole-001
reports/modal/transfer-h4-001
reports/modal/transfer-h4-disk-001
reports/modal/transfer-h4-matched-001
reports/modal/transfer-halfcheetah-001
reports/modal/transfer-hopper-001
reports/modal/transfer-large-001
reports/modal/transfer-walker-001
reports/modal/transfer-walker-h100-001
reports/modal/transfer-wheel-001
reports/modal/windows-001
reports/motion.json
reports/native-results.json
reports/native-results.md
reports/native-rules.json
reports/nvcc.json
reports/official.html
reports/official/bridge
reports/official/contact-parity
reports/official/cross-level
reports/official/drift
reports/official/engine
reports/official/families
reports/official/jointed-rules
reports/official/joints
reports/official/kinetix
reports/official/legacy
reports/official/nabla
reports/official/paper-worlds.json
reports/official/portable
reports/official/results
reports/original-ppo
reports/original-ppo-dense
reports/overlap-baseline
reports/overlap-replay.json
reports/phase1
reports/phase1.json
reports/phase2
reports/phase2-plan.json
reports/pilot
reports/planar
reports/planar-positive
reports/player-duration
reports/player-epoch
reports/player-gradients-forward.json
reports/player-gradients.json
reports/player-inputs
reports/player_domains
reports/player_long
reports/player_long.json
reports/player_matrix
reports/player_matrix.json
reports/positive-controls
reports/ppo-audit.json
reports/ppo-device-cpu.npz
reports/ppo-device.json
reports/procedural-authored.json
reports/procedural-batches.json
reports/procedural-expanded
reports/procedural-linkage.json
reports/procedural-list.json
reports/procedural-sfl.json
reports/procedural-sweep
reports/procedural.json
reports/ray-layers
reports/refined
reports/research.json
reports/sensor-alignment
reports/soak.json
reports/symbolic-reset.npz
reports/symbolic.json
reports/threed
reports/thrust-sweep.json
reports/twod.json
reports/viewer-inspector
reports/visual-native
reports/visual-transfer
reports/wandb/families-verified.json
reports/wandb/verified.json
reports/windows
fixtures/aim2d.json
fixtures/h4-reset.json
fixtures/h4-scene.json
fixtures/h4.xml
fixtures/hashes.json
fixtures/kinetix.json
fixtures/mjlab
fixtures/motion.npz
fixtures/player.json
fixtures/robots
fixtures/thrust.json
fixtures/variants.json
runs/modal-ledger
```
