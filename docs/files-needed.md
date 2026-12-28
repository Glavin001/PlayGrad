# Uncommitted files that would help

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
