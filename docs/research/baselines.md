# Independent baselines

Use these results to check the evaluation pipeline before spending compute on training. The two studies answer different questions. Kinetix measured goal frequency with released generalists. NablaPO trained new policies and measured undiscounted return in the original benchmark simulators. Neither study tests a Kinetix specialist trained with NablaPO.

## Kinetix generalists

The [Kinetix paper](https://arxiv.org/abs/2410.23208v2), [release instructions](https://github.com/FLAIROx/Kinetix/blob/80ee9c292837c825cafaf9889323fdcc212efd1b/README.md#L221-L252) and [checkpoint repository](https://huggingface.co/mbeukman/Kinetix-Checkpoints/tree/ed6b67513ef78fbf86d6fdb424a8ff590eceecb2) describe different experiments. Use the checkpoint repository and release instructions for this table.

We evaluated the [pinned public weights](../../scripts/kinetix_sfl_fetch.py) in original Kinetix `80ee9c2` with Jax2D 1.0.1. Both policies used entity observations and multi-discrete actions. Preserve `legacy_entity_id` for `sfl-paper`. The authored panel used the upstream pretrained example with 20 attempts on each of 74 levels. The procedural panel used the upstream filtered sampler with 512 levels per size (S, M, L) and five attempts each. Each attempt counts once. A level with one success in five contributes 20%.

| Released agent | Authored wins | README target | Procedural wins | Model card target |
|---|---:|---:|---:|---:|
| sfl-paper | 311/1,480 (21.01%) | 22% | 1,869/7,680 (24.34%) | 24.2% |
| sfl-1m-envs | 486/1,480 (32.84%) | 33% | 2,829/7,680 (36.84%) | 37.6% |

These counts support using the released evaluator as a reference. The procedural replay used level key 100 and action key 1. The model cards omit the action key, so exact sample matching remains unresolved. Keep the [procedural evaluator](../../scripts/official_kinetix_random.py) separate from [authored replay](../../scripts/official_kinetix.py). A continuous single-level PPO run has different training data and controls.

**Historical reproduction is open.** Kinetix (arXiv 2410.23208v2, Figures 3–5) trained five seeds per size for five billion interactions per run. The released agents trained on L for 18 billion and M for 376 billion respectively. Neither supplies the five-billion-step M base for fine-tuning. For historical work, use the [v0.1.0 source setup](../../scripts/kinetix-paper-source.sh) with Jax2D 1.0.0 and its original wall offset. Dependencies were reconstructed where unpinned. Inspect resolved Hydra settings before comparing runs. Table 7 gives PPO clipping 0.02 and maximum gradient norm 0.5. Both source profiles resolve to 0.2 and 1.0. Report which protocol you use.

## NablaPO control benchmarks

The [pinned default configuration](https://github.com/sailab-ai/NablaPO/blob/7519cca7154688844a46f1864e962f509298730f/configs/bench/default.toml) is an internal preview recipe. Keep its actor widths 256/256/256, critic widths 256/128, shared observation statistics, EMA decay 0.999, action noise 0.2 and straight-through clamp gradient. Its eight target regression steps use a learning rate of 0.0006. The target clip of 3 and the window cotangent clip of 0 are distinct settings. The [paper](https://arxiv.org/html/2611.39503v1) reports separate fixed and tuned protocols.

Each run used NablaPO 0.1.1 and NablaEngine 1.0.5 with the public generic bench recipe, changing the task only. Training seed 0 ran 24,414 updates × 512 environments × 8 decisions = **99,999,744 decisions per task**. We evaluated the final exponential moving average (EMA) policy with its saved observation normalization. Nominal means use 128 deterministic episodes in NablaEngine. Original means use ten deterministic episodes with the release scorer in dm_control 1.0.51 or Brax 0.14.2 with MJX. The Brax registry requires stripping the `brax-` prefix from the engine ID. Reset populations differ between evaluators.

| Task | Nominal final | Original final | Paper fixed | Paper tuned |
|---|---:|---:|---:|---:|
| DMC Cartpole swing-up | 879.476 | 881.442 | 883 ± 0 | 883 ± 0 |
| DMC Cartpole swing-up sparse | 750.875 | 751.500 | 0 | 675 ± 139 |
| DMC Cheetah run | 916.245 | 916.400 | 917 ± 5 | 919 ± 4 |
| DMC Hopper hop | 361.47 | 368.09 | — | — |
| DMC Hopper stand | 955.57 | 954.96 | — | — |
| DMC Walker stand | 991.53 | 991.51 | — | — |
| DMC Walker walk | 983.27 | 979.69 | — | — |
| Brax HalfCheetah | 15,609.30 | 15,668.33 | — | — |
| Brax Hopper | 2,161.25 | 2,195.99 | — | — |
| Brax Walker2D | 5,437.89 | 5,369.67 | — | — |

Dashes mark comparisons outside this paper audit. DMC Cheetah and Brax HalfCheetah have separate tasks and scoring scales. Ten evaluation episodes of one actor provide no estimate of training-seed variation.

**Sparse Cartpole remains unexplained.** NablaPO (arXiv 2611.39503v1, Appendix E, Tables 26–27) reports five fixed seeds and three tuned seeds for the first three tasks. The public learner samples regression targets across all time indices. The paper distinguishes several gradient estimators, and the release lacks a selector that establishes exact correspondence. Changing noise or horizon alone cannot recover the paper protocol. Agreement on dense Cartpole and Cheetah therefore supports the public implementation on those tasks only.

Before another run, check the [upstream pins](../../locks/sources.txt), [recipe audit](../../scripts/official_nabla.py), [DMC result checks](../../scripts/bench_results.py) and [locomotion evaluation](../../reference/official_bench_families.py). The tables summarize completed experiments. Recomputing scores requires the corresponding weights and evaluation inputs, which are excluded from this source repository. Preserve terminal masks, final EMA selection and original scoring when comparing a new implementation.
