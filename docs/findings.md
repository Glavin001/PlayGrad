# What this research found

State of 2026-12-31. This page is the summary. Every protocol and result, in order: [stability-journal.md](stability-journal.md) ("J" below, with words to search for). One row per run since the Car-Ramp study of 2026-12-28: [runs.csv](runs.csv).
One row per level: [level-status.md](level-status.md). Both learners' settings: [nablapo-vs-ppo.md](nablapo-vs-ppo.md).

## The question and the short answer

Take Kinetix, replace its physics by NablaEngine and its learner by NablaPO. Does it learn with less training than PPO, and do its policies work in original Kinetix?

- **On four levels, yes, counted in decisions played.** NablaPO needed 2.4 to 10 times fewer than PPO on Cartpole, HalfCheetah and Walker by medians, and won Hopper, which PPO did not win in 79M decisions. Three seeds each, scored in original Kinetix.
- **In GPU seconds the advantage is smaller,** and on Cartpole too small to call. A NablaPO decision costs more time than a PPO decision.
- **Car-Ramp, where the car must first back away from the goal: yes, on three of four new seeds** within 16M decisions, with a changed setup and random pushes in training. PPO learned it on none of six runs in 39M.
- **Swing-Up, also of that kind: yes, on three of three new seeds with the same setup,** from .1M, .3M and 4.5M decisions. PPO without pushes learned it on two of three, from 11M and 14M. PPO with pushes was not run there.
- **Rail and Car-Launch: no.** The same setup learned neither on any of three seeds in 16M decisions. So it does not solve this kind of level in general.
- **Not shown:** that one setup works on most of the 74 levels. Lever-Puzzle, Grasp-Hard and Explode-Then-Thrust-Over were not learned in 6M decisions by an earlier setup without pushes and were not tried with the current one. Most levels were never trained.
- **One start per level.** All training and all scores use the level's single authored start, unless a line says otherwise. New layouts were never tested.

## Words used here

| Word | Meaning |
|---|---|
| Training physics | The game as both methods train on it: NablaEngine on a GPU. Scored on the CPU in PlayGrad's MuJoCo version of the same level, a stand-in. On eight levels checked it moves almost the same, except where box hits box on Hopper, Walker and HalfCheetah (J: "Bug audit of our own code") |
| Original | Original Kinetix with its Jax2D physics. Nothing is trained in it, except by the runs called Jax2D + PPO |
| Decision | One command to the game, 1/30 s. A game lasts at most 256. "6M" is six million decisions over all parallel games |
| Learned | Policy without noise or pushes, from the normal start: ten saves in a row win **and** the last ten all win. The time given is the first of the ten. NablaPO is saved every .08M decisions, PPO every .13M up to 2.1M and every .52M after that. The journal's first Swing-Up runs ask only for ten in a row. This page and runs.csv use the full rule |
| Sustained win | Older measure, in point 2: the first save from which 90% of the saves of the next 4M decisions win |
| Limit (also "cap") | How far training may push a policy's average command, `learner.targets.action_bound`. The game accepts -1 to 1. NablaPO's default is 1 |
| Practice starts, `demo-starts`, "head start", "hint" | Half of the training games start along a scripted win. **This is help.** Such a run never counts as solving the level |
| Pushes, `tries` | In half of the training games, half of the stretches of 40 decisions replace the learner's command by one random command. They carry no knowledge of the level, so this is not called help. Scoring never uses them |
| Setup, arm | A named set of changes to NablaPO's released recipe, in [arms.py](../playgrad/stability/arms.py) |

"Does it learn" is judged in the training physics, "does it carry over" in the original. A policy can win in one and lose in the other, so a number without its physics means nothing.

## What we know

**How sure:** *Confirmed* = held on seeds that played no part in choosing the setting. *Measured* = true for the runs named, few seeds. *Hint* = fits, but could be luck.

### 1. NablaPO 0.1.1 has a rounding fault that costs wins on Kinetix. Confirmed

It acts on exact inputs but trains on copies rounded to bfloat16. Kinetix has hundreds of inputs that never change, the recipe divides them by .0001, and that magnifies the rounding.

- Cartpole, 20M decisions, seeds 0 to 5: the last save wins in 1 of 6 runs as released and in 6 of 6 with exact copies. Over 100M decisions both runs as released lost the level for good, and both with exact copies kept it.
- It is the mismatch, not the lost precision: when the policy acts on rounded inputs too, the level is also kept (Cartpole, three seeds).
- Hopper, Walker, HalfCheetah, seeds 1 to 3: exact copies are ahead in 8 of 9 pairs. The permanent loss was seen on Cartpole only. On the others the released learner flickers or finds no win on some seeds.
- Starts 1 to 16 random commands away from the authored one, last policy, original: with exact copies 79% won on Cartpole and 98 to 99% on the other three, as released 5% and 63 to 86%.
- **Use exact copies always** (`fp32-targets`, and every later arm has it). `playgrad/inputs.py` warns before each run. All 74 levels have such inputs.
- Not explained: what starts the collapse, and why HalfCheetah hardly suffers. J: "Cartpole study", "The mismatch is the cause on Cartpole", "Where the mismatch comes from".

### 2. NablaPO needs fewer decisions than PPO on the four first levels. Measured, three seeds each

Medians until a sustained win **in original Kinetix**, so both learning and carrying over are needed. NablaPO with exact copies, otherwise the released recipes. Per run: [ppo-comparison.json](ppo-comparison.json).

| Level | Jax2D + PPO | NablaEngine + PPO | NablaEngine + NablaPO |
|---|---|---|---|
| Cartpole, at gravity 9.81 | 6.3M, 69 s | 9.4M, 18 s | 2.6M, 14 s |
| HalfCheetah | 5.2M, 58 s | 5.8M, 17 s | 0.6M, 5 s |
| Walker | 11.5M, 128 s | 21.5M, 59 s | 3.0M, 30 s |
| Hopper | none in 20M | none in 79M | 3.0M, 22 s |

- Medians count a run without a shown sustained win as the slowest: one HalfCheetah and one Walker run of Jax2D + PPO, which first won too late in their 20M (at the last save, and at 16.3M).
- On Cartpole one PPO seed in NablaEngine (2.1M) lies inside NablaPO's range (1.9M to 3.5M). Another first won at 37M, lost the level and did not get it back by 79M.
- NablaPO **as released**, with the fault of point 1: HalfCheetah 3.2M, Walker 3.6M, Hopper 5.4M (one of three seeds never). Cartpole was won on five of six seeds. Four had lost it by 20M decisions, the fifth lost it later in the 100M run.
- Seconds are learner time on one L4. Not counted: about 15 s of compilation for PPO in NablaEngine, 50 to 74 s in Jax2D, and 22 to 34 s of set-up and saving for NablaPO.
- PPO's settings are the released ones, made for billions of decisions, and were not tuned.
- A fifth level, `l/mjc_walker_easy`: NablaPO wins on three of three seeds, from 1.0M to 1.9M. Our PPO was not run there.
- **NablaPO's Cartpole policies are weaker against noise:** in the corrected test 68.5% of games won at noise .2 against 100% for PPO, and 5.8% against 100% at .4. At .2 NablaPO lost under 1 point on HalfCheetah, Walker and Hopper. At .4 it is weaker on HalfCheetah too (89% against 100%).
  Too few PPO policies won Walker and Hopper to compare, so the test as a whole was inconclusive by its rule. J: "Is NablaPO's fixed action noise a weakness?"

### 3. NablaPO's limit on the average command blocks some levels. Measured, few seeds

With the limit at 1 and noise around it, a policy cannot hold full power. J: "raising the cap alone is enough", "Should the cap follow the noise?"

- Car-Ramp **with practice starts**, original: limit 1 never won in 20M decisions, limit 3 won within 1.2M with nothing else changed. One seed at noise .2, one at .8.
- Swing-Up, training physics, noise .2: the scripted win survives in 0 of 100 games at limit 1 and in 100 of 100 at limit 3.
- Raising it is needed there, **not enough**. Without help, limit 3 at noise .2 won Swing-Up on 1 of 3 seeds, and in the original lost it again after 5.4M. On Car-Ramp without help or pushes limit 3 gave nothing: 0 of 3 seeds in 6M (noise .8), 0 of 1 in 20M (PPO's settings).
- Limits 1.4 and 2 did not do better than 3 on Swing-Up.

### 4. The slopes through the physics help. Measured, one level

Same learner, only the direction of improvement swapped for PPO's trial and error: with slopes the first win came sooner on 3 of 3 seeds (Car-Ramp, practice starts, PPO's settings, limit 3). One of these three lost the level again by 4.6M. J: "slopes win sooner on all three seeds".

- On eight levels a normal step along the slope raised the pay of the next 8 decisions in 80 to 100% of cases. This leaves out the critic's part. J: "Do jumps make the slopes useless?"
- **Slopes can still mislead.** On Car-Ramp they were 4 to 40 times noisier than trial and error, and wrong at some points where the command was beyond the limits of the game. One Swing-Up seed followed its slope into the wrong first push although its critic rated the right one higher.

### 5. Levels that first lead away from the goal

**Working explanation, supported and not proven:** the reward pays for getting nearer, plus 1 for the goal. NablaPO looks 8 decisions ahead, the critic stands for the rest, and a critic that has seen no win rates the spot nearest to the goal best.

- **With practice starts both methods can learn them.** PPO: Car-Ramp (one seed), Swing-Up (three of three). NablaPO: Car-Ramp with limit 3, and Swing-Up in the training physics on two of three seeds at noise .2 (lost in the original at the end) and in both games on three of three at .8.
- **Random commands alone almost never find these wins if they change at every decision:** 0 of 1,000 games on eight levels, against 12 of 1,000 when each command is held for 40 decisions. Four of the 12 were on Car-Swing-Around, which does not count. Training physics, no learner. J: "the recipe learns none of the six levels".
- **Finding wins is not always enough.** Explode-Then-Thrust-Over was won in 16 to 20 training games on every seed, Car-Ramp in hundreds on some seeds, and not learned in 6M.

**Swing-Up without practice starts:**

| | Learned, training physics | Learned, original |
|---|---|---|
| NablaPO, noise .8, limit 3, spread games, **new seeds** 4 to 7, 6M | 2 of 4, from .4M and 1.7M | 2 of 4, from .6M and 2.8M |
| PPO, seeds 1 to 3, 39M | 2 of 3, from 11.0M and 14.2M | 1 of 3, from 16.8M |
| NablaPO with pushes, **new seeds** 8 to 10, 16M | **3 of 3**, from .08M, .25M and 4.5M | **3 of 3**, from .25M, .33M and 4.6M |
| The same, seeds 1 to 3, 6M (seed 1: 5M). *Hint:* these seeds were used to choose the settings | 3 of 3 | 3 of 3 |

The pushes likely make NablaPO more reliable here. 3 of 3 against 2 of 4 cannot prove it. PPO had no pushes on this level, so this is not a comparison of the two learners at equal setups.

**Car-Ramp without practice starts,** frozen setup with pushes, **new seeds** 8 to 11, 16M, every save scored. Confirmed on new seeds:

| | Learned, training physics | Learned, original | From, training physics |
|---|---|---|---|
| NablaPO with pushes | **3 of 4** | **3 of 4** | 3.7M, 5.0M, 10.8M |
| PPO | 0 of 3 | 0 of 3 | not in 39.3M |
| PPO with the same pushes | 0 of 3 | 0 of 3 | not in 39.3M |

- The same setup on earlier seeds, original: 1 of 3 (seeds 1 to 3, 5M to 6M) and 2 of 4 (seeds 4 to 7, 6M). The 3 of 4 above is the clean number.
- In GPU time NablaPO's three learners needed about 56, 74 and 162 s, PPO trained for about 110 s. So in GPU time it is an advantage for two of the three seeds only. PPO was not given more time.
- These are few seeds. At equal pushes it is 3 of 4 against 0 of 3, which chance alone could give (Fisher's exact test, two-sided, p = .14).
- PPO gets no credit for a pushed command. A PPO with a way of exploring made for it, or with much more training, could do better.

**Rail and Car-Launch,** the first levels that played no part in choosing the setup, frozen setup with pushes, new seeds 8 to 10, 16M, every save scored:

| | Learned, either physics | Training games won | What the last policy does (training physics) |
|---|---|---|---|
| Rail | **0 of 3** | about .5%, not growing | Gets to .7 from the goal, the nearest easy spot, as before training, and ends at .7 to 1.0. Finishes a scripted win only over about the last 27 of its 140 decisions |
| Car-Launch | **0 of 3** | .01 to .02% | Stays on the near side of the gap. Hardly ever finishes a scripted win |

On Rail the win is found and not learned: the way leads away from the goal for about 90 decisions. On Car-Launch it is hardly found. PPO was not run on either. J: "Swing-Up on three of three new seeds".

### 6. Four of the five failed Car-Ramp runs of this setup lack only the first quarter of a second. Measured, 2026-12-30

Five runs of `uncapped-noise-spread-tries` had not learned at their last save: seeds 1 (5M), 2, 5 and 6 (6M) and 11 (16M). **Seeds 2, 5, 6 and 11 win when the car is first made to back up for 8 decisions** and is then left to its own policy (averaged policy, no noise, training physics). None does with 4. Seed 1 does not with 8 either.

- So these four have learned the run-up, the jump and the landing, and stop backing up too soon. With more training seeds 5 and 6 did learn it in the training physics.
- Runs with windows of 32, with mixed push lengths or without pushes do not win this way. They lack more.
- Swing-Up looked alike: the failed seed with practice starts needed one forced command, two of the three failed seeds without help 20 forced decisions in the middle of the swing. The third did not win even with 40.
- This replaces the reading "the critic is where it breaks", see "Withdrawn or corrected". J: "Audit of the records".

### 7. Policies do not always carry over to the original

- **Swing-Up:** Jax2D closes gaps in joints by a shortcut that NablaEngine and MuJoCo do not have. With very fine steps both games agree with ours, so this is no error in the port. It decides some wins. Which policies survive it is not known: a check with gravity and motor power changed by up to 5% did not predict it.
- **Car-Ramp:** the frozen setup carried over on all three new seeds that learned. Policies that found faster, riskier ways (`tries-own-wins`) mostly did not. The joint shortcut is not the reason there, and the reason is not known.
- The port itself: rules, masses, motors and rewards match on all 74 levels (`tests/test_level_fidelity.py`, `tests/test_level_steps.py`). Contacts and joints under load differ by design.

## The setup to use now

`uncapped-noise-spread-tries` = NablaPO's bench recipe + exact copies + limit 3 + noise .8 + games spread over time + pushes. 3,900 updates = 16M decisions. **It is the candidate, not the default.** The owner keeps the defaults (limit 1, noise .2) until it is confirmed on more levels.

- Limit 3 and noise .8 came from Car-Ramp with practice starts and were then tried on Swing-Up. The spread was chosen on Swing-Up, the pushes and their length of 40 on Swing-Up and Car-Ramp. So Car-Ramp's seeds 8 to 11 and Swing-Up's 8 to 10 are new seeds, **not new levels**. On the two new levels tried, Rail and Car-Launch, it failed.
- Without the pushes the same recipe learned Hopper and Walker on six of six runs in 6M (original). With the pushes these two were not run.
- 6M decisions are too short to judge it: two Car-Ramp seeds that failed at 6M learned it later in the training physics.

## What was tried. Do not repeat without a new reason

"No" means: not within the decisions given, on the seeds given.

| Tried | On | Result | Search the journal for |
|---|---|---|---|
| `sync-ema`, `fp32-critic`, `half-step`, `frozen-norm`, `long-window`, `no-critic` | Cartpole, 20M, rounding fault present | None stops the collapse, three seeds each. Says nothing about the repaired learner | "Cartpole study" |
| `fp32-targets` as it is | Car-Ramp, Swing-Up, Lorry, 20M, one seed each | No | "Round one" |
| `fp32-targets` as it is | Thruster-Control-Right, 5M, 3 seeds | No. One seed won 6,015 training games, then its critic unlearned the win | "Why a win is found and lost again" |
| A slope for thrusters that are off | the same | 1 of 3, against 0 of 3. Inconclusive | "The thruster test is inconclusive" |
| Practice starts at limit 1 | Car-Ramp, 20M, one seed | No, also not with noise .8 or with PPO's settings (18.5M). All three had the limit at 1, so they do not test noise or settings fairly | "Runs 1 and 2 made braking the right choice" |
| PPO with NablaPO's settings, practice starts | Car-Ramp, 40M, one seed | No. PPO with its own settings: yes, from 18.4M | "with NablaPO's settings PPO does not learn it either" |
| Limit 3, normal starts, PPO's settings | Car-Ramp, 20M, one seed | No | "Without the hint nothing is learned" |
| Limit 1.4 | Swing-Up, 6M, 3 seeds | 0 of 3 | "cap 1.4 against 3" |
| Limit 2 | Swing-Up, 6M, 7 seeds | 3 of 7, against 4 of 7 at limit 3. Policies that park stay parked | "cap 2 does not help" |
| Noise .8 alone, no help | Swing-Up, 6M, 3 seeds | 1 of 3 in the training physics, as at .2 | "without help more noise" |
| Games spread over time | Swing-Up, 6M | 2 of 3, then 2 of 4 new seeds. Every seed that found the win kept it | "spread-out games" |
| The recipe without pushes | Car-Ramp, 6M, 3 seeds | No | "and Car-Ramp on none" |
| The recipe without pushes | Car-Launch, Rail, Lever-Puzzle, Grasp-Hard, Explode-Then-Thrust-Over, and Car-Swing-Around, which does not count, 6M, 3 seeds each | 0 of 18 | "learns none of the six levels" |
| The setup with pushes | Rail, Car-Launch, 16M, 3 seeds each | 0 of 6 | "Swing-Up on three of three new seeds" |
| Windows of 32 with 128 games | Car-Ramp with pushes, 6M, 4 seeds | 0 of 4. Fewer games at once may be the reason | "Result of experiment 1" |
| NablaPO's `replay_starts` | the same | No better than without | "Result of experiment 1" |
| Starting along its own wins | the same, two seeds on to 16M | Learns in the training physics on 4 of 4, in the original at the end on 1 of 4. Not used | "Result of the one fix" |
| Pushes of mixed length | the same | 0 of 4, finds the fewest wins | "Result of experiment 1" |
| True hinges in place of springs | Swing-Up, replays, no training | Nearer to fine-step physics, not nearer to the original | "true hinges" |
| Copying Jax2D's joint shortcut | Swing-Up, replays | Does not bring our version nearer | "why wins on NablaEngine are lost" |
| Searching for wins | 74 levels | A found win proves that a level can be won. Finding none proves nothing. Stopped at the owner's request | "Correction, 2026-12-28" |

**Traps in levels**

- **Leave out of comparisons:** `l/car_swing_around` (its goal ball rolls away in our physics and not in the original, so wins there are not wins in Kinetix) and `l/h6_lorry` (a win is about 1.5% luck as authored).
- `l/hard_cartpole_wheels` and `l/hard_beam_balance` can only be balanced as shipped. Whether `l/hard_cartpole_thrust` can be won in the original is open.
- **Ten levels run at the authors' gravity here,** which public Kinetix lost through a bug (`playgrad/gravity.py`). `l/h4_cartpole` now has 2.2. All Cartpole results on this page were made at 9.81, before that change, and are not comparable with the paper's. It has not been trained at 2.2.
- `s/h9_explode_then_thrust_over` starts with overlapping bodies that the two games push apart differently, and in `l/h0_angrybirds` the pillars fall more easily in ours. Expect poor carrying over.

## Withdrawn or corrected

If an older text or commit says one of these, it is wrong or was not shown.

| Earlier claim | Now |
|---|---|
| "The critic is where it breaks" on Car-Ramp, because it rates the winning run too low (2026-12-30, experiment 1) | Not shown. A critic rates **its own** policy, and the comparison was with the winner's. Measured against what its own policy earns, more than half of that gap goes away. What is left, about .15 to .3, may matter or not. What four of the five failed runs lack is the first 8 decisions |
| "The cap was what blocked Swing-Up" | True for one seed. At limit 3 without help two others failed |
| "NablaPO's failure on Car-Ramp is its way of improving the policy" | The limit of 1 was still on. With limit 3 it learns from the same starts |
| "The critic knows that full drive pays and the policy ignores it", "nothing on the run-up is learned" | Moving the policy's own commands changed almost nothing there, and the run-up was good enough. Braking on the ramp hid it |
| "The PPO run that wins never brakes" | From a wrong copy of PPO's network. It brakes first too |
| The clip removes the gradient beyond ±1, so a collapsed policy cannot return | The recipe passes that gradient on |
| The rounded regression keeps the policy right at the rounded inputs | Collapsed policies do not play better on rounded inputs |
| "Only 4 to 12% of the robots' slopes are usable" | A step along the slope raises the score in 80 to 92% of cases on them |
| Policies carry over because they have more reserve | One with full reserve in that check still lost in the original |
| Noise that can turn the motor round frees parked policies | Not at limit 2 |
| The paper's 18% on Swing-Up is what PPO does on our physics | Our PPO learned it on 2 of 3 seeds there |
| Seven levels "impossible" | Five were shipped with the wrong gravity, a Kinetix bug. Two are balancing tasks |
| The cause of the Swing-Up gap is the elbow stop | It is Jax2D's position correction of joints |
| "Never learned" at 6M | Not within 6M. This holds for every 6M result here |
| Noisy scores of NablaPO policies before 2026-12-29 | Too low when commands exceed 1, because the scorer limited the command before the noise |
| [GOAL.md](../GOAL.md), [baselines](research/baselines.md), [transfer](research/transfer.md) and [retention](research/retention.md): "Hopper has no learned win", "the next question is why wins are lost" | With exact copies Hopper is won on every seed. The cause of the Cartpole loss is point 1 |

## Open

1. What would let the learner carry a found win further back, as Rail needs? Longer windows, remembered states and own wins did not help on Car-Ramp at 6M. They were not tried on Rail.
2. Do the pushes harm levels that already work (Hopper, Walker)? Not run.
3. Why does the learner not extend the first move back on Car-Ramp, when 8 decisions of it are enough to win? Its window is 8 decisions.
   And does PPO, with or without pushes, learn Rail or Car-Launch on our physics? The paper's PPO reaches 0% and 40% in the original.
4. PPO with more training or an exploring method of its own on Car-Ramp.
5. Other starts and layouts than the authored one.

## How to repeat it

**Install, CPU only.** Enough to score saved policies in both games, play the scripted wins and run the level tests. Tried from a fresh clone on 2026-12-31 (Linux x86-64, Python 3.12, `uv`, about 2 GB):

```sh
git clone https://github.com/Glavin001/PlayGrad.git && cd PlayGrad
head -n 3 locks/sources.txt > /tmp/sources.txt && bash scripts/sources.sh /tmp/sources.txt
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python mujoco==3.17.0 jax==0.12.0.1 numpy pytest
uv venv --python 3.12 .venv-kinetix && uv pip install --python .venv-kinetix/bin/python --require-hashes -r locks/kinetix-linux-x86_64.txt
PYTHONPATH=. JAX_PLATFORMS=cpu .venv/bin/python -m solutions.run --ours l/rail l/h2_car_ramp    # the scripted wins
```

**Install for training.** Needs an NVIDIA GPU. The published runs used [Dockerfile.modal](../Dockerfile.modal). In place of the line for `.venv` above, it does:

```sh
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python --require-hashes -r locks/cuda-linux-x86_64.txt
uv pip install --python .venv/bin/python --no-deps ./upstream/NablaPO nablaengine==1.0.5
```

Scoring PPO runs in the training physics needs this environment too.

**Train.** One update is 4,096 decisions for NablaPO (5,376 for `tries-replay`) and 131,072 for PPO. OUT must not exist yet.

```sh
PYTHONPATH=. .venv/bin/python -m playgrad.stability.run uncapped-noise-spread-tries l/h2_car_ramp OUT --seed 8 --updates 3900
PYTHONPATH=. .venv/bin/python -m reference.ppo_study nabla-tries l/h2_car_ramp OUT --seed 1 --updates 300    # nabla: without the pushes
```

The Car-Ramp table is from commit `ec6a3dad360529bf820e83b8d9a829046e8fb4cf`. The commit of every other run is in the journal. On one GPU image the same commit, arm and seed gave bit-identical runs on Cartpole. To repeat a Cartpole number, check out its old commit (`7b834ef` for NablaPO, `6f64392` for PPO), because of the gravity.

**On Modal, as the published runs.** It needs `pip install modal` and the owner's login, because the image and the volume exist only there. Paid runs need the owner's approval. COMMIT is the full 40-digit hash of a pushed commit, TOTAL the number at the end of the ledger in the journal. Without `--execute` it prints the worst-case cost and stops.
Results go to `/COMMIT8/LEVEL-ARM-sSEED` on the volume `playgrad-stability`, and a run stops if that folder exists. For PPO the updates are in the job: `[["ppo-nabla-tries",1,300]]`.

```sh
python scripts/stability_modal.py --commit COMMIT --scene l/h2_car_ramp --jobs '[["uncapped-noise-spread-tries",12]]' --updates 3900 --no-score --spent TOTAL
modal volume get playgrad-stability /COMMIT8/h2_car_ramp-uncapped-noise-spread-tries-s12 .
```

**Score.** CPU, one to three minutes per run and physics. Then print the row for `runs.csv`. An empty `training_games_won` means that PPO's log does not hold the number. Not in that file: the Cartpole study, the four-level comparison and the first runs on hard levels, which came before it.

```sh
JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m reference.score_saves training OUT
JAX_PLATFORMS=cpu PYTHONPATH=.:upstream/Kinetix .venv-kinetix/bin/python -m reference.score_saves original OUT
PYTHONPATH=. .venv/bin/python -m reference.score_saves table OUT
```

The saved policies of the published runs are not in the repository (about .6 GB per run). They are on the owner's Modal volume. Without them, `runs.csv` can be checked only by training again.

**Look inside a run:** `reference/first_push.py` (is only the start missing?), `reference/take_over.py` (from how late in a scripted win can the policy finish it?), `reference/critic_check.py` (is the critic wrong about its own policy?), `reference/joint_correction.py` (is a loss in the original the joint shortcut?), `reference/random_tries.py` (can random commands win a level?).
