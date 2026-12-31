# NablaPO against Kinetix's PPO: every difference

Two learners, as we run them: NablaPO's bench recipe with the full-precision storage fix (arm `fp32-targets`) and Kinetix's PPO, profile `matched`, through `playgrad/native_ppo_bridge.py`.
The current NablaPO setup, `uncapped-noise-spread-tries`, changes four things of this list: limit 3, noise .8, games spread over time, random pushes. Results of all of it: [findings.md](findings.md).

**How complete is this?** All settings of both are listed, and `tests/test_learner_audit.py` fails if one is missing or has another value. Differences that are not settings come from reading the code that runs. No test can prove that reading complete.
The same test pins the files that were read, so a new version asks for a new reading.

**What went wrong before.** The first comparison (2026-12-28, "is it NablaPO's settings") was written by hand and started from PPO's settings: which of these does NablaPO have too? A mechanism that only NablaPO has could not come up. That is how the limit on the
average command (`learner.targets.action_bound`) was missed, and also `learner.targets.clip`. It was not a full audit and should not have been read as one.

## Limits that only NablaPO has

These are the ones like the cap. "Tested" means changed alone on Car-Ramp with practice starts along a scripted win (the "head start"), unless stated. State of 2026-12-30.

| # | What NablaPO does | What PPO does | Tested? |
|---|---|---|---|
| 1 | **The average command cannot be trained beyond +-1.** Each target is clipped to it, and noise is added on top | No limit. The environment clips the command that was played | **Yes. It was what blocked Car-Ramp with the head start**: limit 1 never wins, limit 3 does (limit 1: one seed per setup. Limit 3: one seed with NablaPO's recipe, three with PPO's settings, of which one lost the level again). Without the head start limit 3 alone won Swing-Up on one of three seeds and lost it later in the original, and never won Car-Ramp |
| 2 | **A thruster that is off gives no signal.** Thrusters use 0 to 1, NablaPO's repair for clipped commands (`clamp_grad`) covers -1 to 1. So below 0 the slope is exactly 0 | Below 0 also does nothing, but large noise turns the thruster on now and then, and PPO learns from that | **Inconclusive.** Arm `thruster-slope`, Thruster-Control-Right, 5M decisions: with a slope one seed of three learned, without it none. Measured: slope 0 at -.05, not 0 at +.05. 32 of 74 levels have thrusters, 4 of those in our training list. Noise of .2 rarely gets out of -.5 |
| 3 | **Winning and losing have no slope.** The +1 or -1 is a jump. The learner sees it only through the critic, at the end of an 8-decision window. In the window that contains the end of the game it sees nothing of it, which hits the last 8 commands: the last always, the one before it in 7 of 8 cases, and so on | The result itself is in the signal of every command before it | No. Part of using slopes |
| 4 | **Beyond +-1 the slope at the limit is passed on**, although moving the command there changes nothing | No slopes | Measured: wrong by far at such points. It did not stop the learner from winning |
| 5 | **One sample's slope is cut to 3 times the batch median** (`targets.clip`). When most cars are parked the median is tiny, so decisive moments are cut most (18 to 21% of samples) | No such cut | Not needed: wins with and without it once limit 1 is raised |
| 6 | **Every update moves the targets by a fixed average distance** (`step_rms`), also when the slopes are only noise | Advantages are scaled per minibatch too, but the change of each command's probability is limited to 20% per update | Only on Cartpole with the rounding fault present: half the step did not help. Says nothing about the repaired learner |
| 7 | **Inputs are cut at 10 standard deviations** | Raw inputs, no cut | Checked along the winning run: 0 to 2 of 679 inputs are cut, in 2 of 75 moments. Hardly matters here |
| 8 | Non-finite slopes, rewards and values are set to 0 | They would break the run | No |

## Limits that only PPO has

| What PPO does | NablaPO | Tested? |
|---|---|---|
| Limits the change of each command's probability to 20% per update (`clip_eps`) | None | No |
| Limits the change of the critic's value to .2 per update | None | No |
| Bonus for noise (`ent_coef`). Together with learned noise this keeps it exploring. Unused channels grew to 1.8 | Fixed noise, no bonus | Fixed .8: yes, wins with limit 3. The bonus: no |
| One limit on the size of the whole update, policy and critic together (`max_grad_norm`) | Critic only | No |

## Other differences

| Topic | NablaPO | PPO | Tested? |
|---|---|---|---|
| Signal | Slopes through physics and critic | Trial and error | Yes, inside NablaPO with PPO's settings and limit 3, 3 seeds: slopes win sooner |
| Start of the games | NablaPO's own code spreads them over the episode. Our task left that out until the arms named `spread` | All start together | Swing-Up without head start, noise .8: two of three seeds learn with it, one of three without (training physics). A hint only |
| Trying | Noise at every decision. Arms named `tries` add random commands that last 40 decisions | Noise at every decision. `ppo-nabla-tries` adds the same | NablaPO: yes, it then learns Car-Ramp without head start on three of four new seeds in 16M, and Swing-Up on three of three. Not Rail or Car-Launch (three seeds each). PPO on Car-Ramp: not learned in 39M (three seeds). It won about 1.4% of its training games with the pushes, none without, and did not improve |
| Noise | .2, fixed, all six channels | Learned per channel, starts at 1, .78 on the motor at its breakthrough | .8 fixed. Car-Ramp with head start: no win at limit 1, wins at limit 3, not sooner than .2 (one seed each). Swing-Up with head start, limit 3, training physics: three of three seeds learn against two of three at .2. Without it: one of three at both |
| Decisions before the critic takes over | 8 | 64 | 32, with 128 games in place of 512 (arm `tries-window32`, Car-Ramp, no head start, 6M decisions): none of four seeds learned, against two of four at 8. The fewer games may be the reason |
| Decisions per update | 4,096 | 131,072 | No |
| Policy training steps per 131,072 decisions | 256, of 4,096 samples | 256, of 4,096 samples | Equal |
| Critic training steps per 131,072 decisions | 640, of 1,024 samples, own optimizer | The same 256 steps, one loss for both | No |
| Learning rates | 6e-4 policy, 2e-4 critic, falling to a tenth over 100M decisions | 5e-5, constant | No |
| Adam | Policy: b2 .95, eps 1e-8. Critic: b2 .999, eps 1e-8 | b2 .999, eps 1e-5 | No |
| Samples for a step | Drawn at random, repeats possible | Whole 64-decision pieces of 64 games, each used 8 times | No |
| Discount, lambda | .99, .95 | .995, .9 | Only together (arm `demo-starts-ppo-settings`) |
| Networks | Policy 3 x 256, critic 256 and 128, separate | First layer of 128 shared, then 5 x 128 each | Only together |
| Activation | SiLU | First layer ReLU, the rest tanh | No |
| Start values | He, last layer .01 for both | Orthogonal, last layer .01 policy, 1 critic | Only together |
| Inputs | Normalized by running statistics | Raw | Only together |
| Out of time | Worth what the critic says about the last state | Worth 0 | Only together |
| Policy that is scored | Running average | Newest | Both were scored |
| Order | Policy first, then critic | Both at once | No |
| Arithmetic | tf32 in the networks | JAX's default | On Cartpole with the rounding fault present: a more precise critic did not help |
| New games | From 512 prepared starts, renewed every 16 updates | A new draw each time | No. Same distribution |
| Clipped command | 1 - 1e-4 | 1 | No |

**Checked to be the same:** level, physics engine, observation, six command channels, reward, end of a game, 256-decision limit, noise-free scoring in original Kinetix.

**What is still open.** PPO with NablaPO's settings has no limit of the first kind and still failed. A likely reason, not tested: at noise .2 a policy that brakes at -.7 practically never plays full drive, so trial and error has nothing to learn from.

## All settings of NablaPO

- Task: `task.family = playgrad_kinetix_engine` `task.env = l/h2_car_ramp` `task.squash = clip` `task.clamp_grad = ste`
- Data: `learner.num_envs = 512` `learner.window.horizon = 8` `learner.window.act_noise = 0.2` `learner.gamma = 0.99` `learner.window.truncation_value = next` `learner.window.restart_value = False` `sampler.env_reset_every = 16`.
  `learner.window.max_episode_steps = 1000` never applies, the level ends at 256
- Policy: `learner.targets.enabled = True` `learner.targets.steps = 8` `learner.targets.windows = 1` `learner.targets.step_rms = 0.1` `learner.targets.step_floor = 0.3` `learner.targets.lr = 0.0006` `learner.targets.batch = 4096` `learner.targets.clip = 3.0`
  `learner.targets.action_bound = 1.0` `learner.targets.eps = 1e-08` `learner.optim.b1 = 0.9` `learner.optim.b2 = 0.95`
- Critic: `learner.critic.hidden = (256, 128)` `learner.critic.lam = 0.95` `learner.critic.epochs = 5` `learner.critic.minibatches = 4` `learner.critic.state = pre` `learner.critic.init = he` `learner.critic.activation = silu` `learner.critic.out_scale = 0.01`
  `learner.critic.lr = -1.0` (that is `learner.optim.lr = 0.0002`) `learner.critic.grad_clip = 1.0` `learner.critic.b1 = 0.9` `learner.critic.b2 = 0.999` `learner.critic.norm_kind = count` `learner.critic.norm_eps = 1e-08` `learner.critic.norm_source = pre`
- Networks, schedule, average: `learner.actor.hidden = (256, 256, 256)` `learner.actor.out_scale = 0.01` `learner.actor.precision = tf32` `learner.actor.init = he` `learner.actor.input_norm = True` `learner.actor.activation = silu`
  `learner.schedule.decay_steps = 24414` `learner.schedule.decay_to = 0.1` `learner.schedule.critic_decay_to = -1.0` (as the policy's) `learner.ema.decay = 0.999` `learner.ema.warmup = True`
- Switched off: `task.integrator = ` `task.refine = 0` `task.iterations = 0` `learner.aux = ()` `learner.window.cot_clip = 0.0` `learner.window.mask_after_done = False` `learner.window.term_penalty = 0.0` `learner.window.term_penalty_offsets = ()`
  `learner.window.hoist_encoder = False` `learner.window.group_stats = False` `learner.window.fail_penalty = ()` `learner.targets.mirror_loss = 0.0` `learner.targets.steps_early = ()` `learner.targets.clip_to_range = False` `learner.targets.update_rms_clip = 0.0`
  `learner.critic.value_bound = False` `learner.critic.norm = none` `learner.critic.epochs_late = ()` `learner.critic.skip_loss = 0.0` `learner.optim.global_clip = 0.0` `learner.optim.elem_clip = 0.0` `learner.optim.halt_grad_norm = 0.0`
  `learner.optim.skip_grad_norm = 0.0` `learner.optim.muon_rms = 0.0` `learner.optim.mup_scale = False` `learner.schedule.warmup_steps = 0` `learner.schedule.decay_start = 0` `learner.schedule.boost = ()` `learner.schedule.drop = ()`
  `learner.actor.input_ema = 0.0` `learner.actor.norm = none` `techniques = ()`
- No effect with the settings above: `task.clamp_tau = 0.3` `learner.window.fail_tau = (0.02, 0.04)` `learner.critic.norm_rate = 0.01` `learner.optim.mup_base = 256.0` `learner.actor.latent = 32`, and `learner.window.remat = True` (memory only)
- Whole parts not used: data collector (`learner.collector.replay_steps = 0`), world model (`wm.mode = off`), start sampler (the task resets itself). `eval.*` and `run.*` decide only saving, scoring and length.

## All settings of PPO

- Data: `num_train_envs = 2048` `num_steps = 64` `gamma = 0.995` `gae_lambda = 0.9` `rms_norm = False` `total_timesteps = 10737418240` `num_updates = 81920` (we stop earlier, and the learning rate does not depend on it) `seed = 0`
- Update: `clip_eps = 0.2` `ent_coef = 0.01` `vf_coef = 0.5` `max_grad_norm = 1.0` `lr = 5e-05` `anneal_lr = False` `warmup_lr = False` `update_epochs = 8` `num_minibatches = 32` `full_minibatch_shuffle = False`
- Networks: `activation = tanh` `actor_depth = 5` `actor_width = 128` `critic_depth = 5` `critic_width = 128` `recurrent_model = False` `separate_actor_critic = False` `permutation_invariant_mlp = False` `permute_state_during_training = False`
  `dropout_prob = 0.0` `override_model_depth = -1` `override_model_width = -1`
- Task: `observation_type_str = symbolic_flat` `action_type_str = continuous` `dense_reward_scale = 0.1` `frame_skip = 2` `env_size_name = l` `train_level_mode = list` `dummy_env = False` `load_from_checkpoint = None`
- Size of the level tables: `num_circles = 4` `num_joints = 6` `num_motor_bindings = 4` `num_polygons = 12` `num_thruster_bindings = 2` `num_thrusters = 2`
- No effect here (other networks, warmup, random levels, saving, logging, names): `EVAL_ON_SAMPLED` `action_type` `aggregate_mode` `checkpoint_download_dir` `checkpoint_human_numbers` `checkpoint_save_freq` `cnn_mode` `economical_saving` `encoder_size`
  `env_name` `env_params` `env_size_type` `eval_freq` `eval_levels` `eval_num_attempts` `extra_run_name` `filter_levels` `full_attention_mask` `group` `group_auto_prefix` `hash` `initial_lr` `joint_thruster_block_hidden_dim_multiplication`
  `joint_thruster_block_num_layers` `legacy_entity_id` `level_filter_n_steps` `level_filter_sample_ratio` `load_only_params` `log_buffer_freq` `log_model_metrics` `log_save_path` `multilayer_joint_thruster_mixing` `num_eval_levels` `num_heads` `num_repeats`
  `observation_type` `peak_lr` `random_hash` `run_name` `save_path` `save_policy` `should_log_videos` `skip_initial_eval` `static_env_params` `symbolic_embedding_dim` `train_levels_list` `transformer_depth` `transformer_encoder_size` `transformer_ffn`
  `transformer_size` `use_wandb` `video_frequency` `wandb_entity` `wandb_mode` `wandb_project` `warmup_frac`
