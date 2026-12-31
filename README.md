# PlayGrad

PlayGrad is a research environment for training game agents with differentiable physics. The central experiment trains a policy with NablaEngine and NablaPO, freezes the network and observation statistics, then runs it in the original Kinetix game with Jax2D. Each simulator supplies its own observations at every decision.

**Continuing the research? Start with [docs/findings.md](docs/findings.md).** It holds the conclusions so far, how sure each one is, what was tried and should not be repeated, which earlier claims were wrong, and how to repeat a run.

| Then | For |
|---|---|
| [docs/runs.csv](docs/runs.csv), [docs/level-status.md](docs/level-status.md) | One row per run of the later studies, one row per level |
| [docs/stability-journal.md](docs/stability-journal.md) | Every protocol, result and correction since 2026-12-28, and the spend ledger |
| [docs/nablapo-vs-ppo.md](docs/nablapo-vs-ppo.md) | Every setting in which the two learners differ |
| [Benchmarks](docs/research/baselines.md), [transfer](docs/research/transfer.md), [lost wins](docs/research/retention.md), [engineering checks](docs/research/engineering.md), [critic](CRITIC_PLAN.md), [first plan](GOAL.md) | Work before 2026-12-28, one training seed. Parts are superseded, as the findings page says |
| [CLAUDE.md](CLAUDE.md) | How experiments are planned, run and recorded here |

This repository contains source code, tests, research summaries, dependency specifications and license notices. Checkpoints, experiment logs, credentials, recorded episodes, generated fixtures and training dashboards are excluded. The [per-training results of BehaviorGrad](docs/research/data) are the exception and are included. Some analysis scripts and tests require separately generated results.

## Start in a Linux container

Run these commands from the repository root on a host with Docker Compose. Bootstrap needs network access to fetch pinned upstream projects and packages. It uses separate Python environments for PlayGrad, Kinetix and Player-1. The CPU service defaults to six CPUs and 12 GiB of memory. The committed CPU dependency locks target Linux ARM64. On a new architecture bootstrap resolves its own lock files from the inputs in `locks/`. Review them before comparing results between machines.

```sh
docker compose build dev
docker compose run --rm dev bash scripts/bootstrap-cpu.sh
docker compose run --rm dev gamebench inventory --upstream upstream --check locks/inventory.json
docker compose run --rm dev python -m pytest -q \
  tests/test_compare.py tests/test_levels.py \
  tests/test_wandb_backup.py tests/test_wandb_cpu_host.py
```

This test selection exercises level construction and stepping on all 74 Kinetix scenes, control derivatives, branching and backup safeguards. It needs no saved policies, GPU or account credentials.

To launch the browser viewer, run `./gamebench play --task kinetix/s/h4_thrust_aim`. The viewer binds to loopback on port 8080. Use a private port forward for a remote machine. Manual controls work without trained policies. The agent and saved evaluation views need their corresponding local files.

Generate the original reference fixtures for additional tests with the following command.

```sh
docker compose run --rm dev gamebench fixtures --suite all --split conformance --scope local --out fixtures
```

## Research entry points

| Area | Entry point |
|---|---|
| Tasks as short programs that teach | BehaviorGrad: [overview with results](docs/overview.md), [guide](docs/behaviorgrad.md), [roadmap](docs/roadmap.md) |
| Simulation and state branching | [Runtime](playgrad/runtime.py) and [viewer](playgrad/viewer.py) |
| Kinetix scene mapping and controls | [Levels](playgrad/levels.py) and [task interface](playgrad/official_bridge.py) |
| Original game and policy scoring | [Kinetix evaluator](reference/official_bridge_policy.py) |
| Reproducing the released recipes | [Kinetix](scripts/official_kinetix.py) and [NablaPO](scripts/official_nabla.py) |
| Procedural generation | [Source provenance and usage](notices/procedural.md) |
| Cross-simulator comparisons | [Feedback](scripts/family_feedback.py) and [evaluation](scripts/family_report.py) |
| Loss of previously successful behavior | [Checkpoint swaps](reports/official/families/retention/replay.py), [controller handoffs](reports/official/families/retention/branch.py) and [training signals](reports/official/families/retention/signals.py) |

The diagnostic scripts under `reports/` expect inputs from the corresponding research runs. The full test suite also checks archived evidence. A clean source checkout can run the test selection above independently. Preserve the original recipes and report any protocol differences. The small custom configurations support exploratory tests.

## Optional services

Automatic Weights & Biases backup is off by default. Set `PLAYGRAD_WANDB=1`, `PLAYGRAD_WANDB_ENTITY` and `WANDB_API_KEY` on the host to enable post-run sync. The owner must match the authenticated user and the target project must already be private. Set `PLAYGRAD_WANDB_PROJECT` to change the default project name, `playgrad`. Keep secrets outside the checkout.

GPU submission is separate from local setup. The Modal launcher expects an operator-provided CLI image and a read-only configuration volume containing `modal.toml`. Configure them with `PLAYGRAD_MODAL_IMAGE` and `PLAYGRAD_MODAL_VOLUME`. Preserve the existing budget ledger when moving an ongoing experiment to another host. A fresh checkout has no knowledge of earlier charges. Never submit a paid run from a stale or empty ledger for an existing budget.

See [upstream pins](locks/sources.txt), [third-party notices](notices/) and the [license](LICENSE).
