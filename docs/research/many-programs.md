# Does a student that learns many programs understand a new one?

So far every student learnt one task, or one family of tasks. That can show better training, not a general model. Here one student learns hundreds of different programs and then meets programs it has never seen, some of a kind it has never seen.

The question, arms and rules were written and committed before the runs. Results follow at the end.

## Programs

Written by chance in the language itself, as ordinary `bg.Game`s, and solved exactly.

| Family | Kind of rules |
|---|---|
| resources | Turn some things into others. Room is limited, what is used up is gone |
| jugs | Fill, empty and pour until one jug holds exactly so much |
| switches | Every button flips some lamps, and may need another lamp to be on |
| registers | A tiny calculator: add, double, subtract, up, down, until the numbers are right |

Kept are programs with at most 200 states that need at least 4 moves and that two thoughtless habits win in at most 20% of games within twice the fewest moves: taking any allowed option, and taking whatever gets closest to the goal right away. Two programs count as the same if they have the same number of states at every distance from the win, the same starting amounts and the same chance to win by luck. No test program is among the training programs.

## What the student reads

[The same description for every program](../../behaviorgrad/reading.py), derived by the language: how much there is of each quantity and how the goal comes closer if it grows or shrinks. Whether each option is allowed, how many needs are unmet, how far the goal is after it. What each option does to each quantity, and what it still needs of it. No names, no family, no hint which option is good.

The student is a small network in which quantities and options tell each other about themselves, six rounds with the same weights. It takes any number of either, in any order.

## Arms

Every student gets 1,600 updates of 128 moments. One of the four families is left out completely, in turn over the seeds.

| Arm | Programs it trains on | Learns from |
|---|---:|---|
| 8 programs | 8 | Its own games, all best moves |
| 64 programs | 64 | The same |
| 512 programs | 512 | The same |
| 512, copy | 512 | One perfect game per program |
| 512, win | 512 | PPO, rewarded for the win. It needs no solution |

What is allowed is part of the description, so it is not taught.

**Changed before the first study run.** The first version left out only programs that are won by luck. Tuning runs then won 53 to 68% of resource programs they had never met a kind of, whatever they had been taught. A check without any learning explained it: always getting closest to the goal right away won 67% of those programs and 78% of the register programs. Such a test measures a habit. So the rule above was made stricter, for training and test programs alike, and everything was tuned again. Jugs may also start partly filled now, because only about 300 different programs exist with empty ones.

## Measures

Share of programs won with the student's favourite moves, within twice the fewest.

1. **New programs, known families.** 300 programs, 100 of each family it trained on.
2. **New programs, new family.** 100 programs of the family that was left out. This is the main measure.
3. **Learning one new program.** The student from the 512 arm is taught single programs of the new family, 16 of them, 32 moments per update, looked at every 5 updates and for at most 100. Counted are the updates until it wins, 105 if it does not. The same for a student that starts from nothing.

**Tuning.** Rates .001 and .003 on seeds 100 and 101, which leave out resources and jugs. Every arm uses its own best rate by the mean of measures 1 and 2.

**Runs.** Seeds 0 to 7, so every family is left out twice.

## What would count

- "More programs make a more general student" only if 512 beats 8 programs on the main measure with a paired 95% interval above zero.
- "Judging every option generalises better" than copying, or than rewarding the win, only if the 512 arm beats it on the main measure in the same way.
- "It learns a new program faster" only if the updates from many programs are fewer than from nothing, over the 8 runs, with a paired 95% interval that excludes zero.
- The four families are also shown one by one, because a mean can hide a family where nothing carries over.

## Results, first round

40 runs, 8 per arm. In brackets the lowest and highest run.

| Taught with | Programs it trained on | New programs, known families | New programs, new family |
|---|---:|---:|---:|
| 8 programs | 100.0 | 17.9 (14 to 23) | 8.6 (0 to 22) |
| 64 programs | 97.7 | 34.8 (28 to 40) | 10.9 (1 to 24) |
| 512 programs | 55.4 | **44.3** (35 to 58) | **13.0** (0 to 31) |
| 512, copy | 70.4 | 41.8 (33 to 51) | 12.2 (0 to 37) |
| 512, win | 20.1 | 20.6 (4 to 34) | 10.2 (3 to 22) |

| Paired comparison (95% interval) | New programs, known families | New programs, new family |
|---|---|---|
| 512 against 8 programs | +26.4 (+22.1 to +30.7) | +4.4 (-4.6 to +13.3) |
| 512 against 64 programs | +9.5 (+5.8 to +13.2) | +2.1 (-4.2 to +8.4) |
| 512 programs against copying | +2.5 (-0.6 to +5.6) | +0.8 (-9.4 to +10.9) |
| 512 programs against rewarding the win | +23.7 (+16.2 to +31.3) | +2.8 (-4.8 to +10.3) |

| New family | Untrained | After many programs | Updates to learn one new program, from many | from nothing |
|---|---:|---:|---:|---:|
| resources | 1 | 24 | 11 | 20 |
| jugs | 0 | 0 | 21 | 42 |
| switches | 0 | 0 | 39 | 75 |
| registers | 11 | 27 | 24 | 37 |

By the rules above:

- **More programs make a more general student: not shown.** They clearly help on new programs of known families. On a new family the interval includes zero.
- **Judging every option generalises better: not shown.** Not against copying one perfect game, and on a new family not against rewarding the win either.
- **It learns a new program faster: yes.** 19.7 updates fewer (10.3 to 29.2), about half, in all four families. Part of it is that some programs are won at once.

Nothing at all carries over to jugs and switches at first sight. In these an option hardly ever has the same effect twice (1% and 4% of the options, against 100% in resources and 38% in registers). That was looked up afterwards and four families are too few to prove a cause.

## Second round: was it too little training?

Written after 27 of the 40 runs above, before any run of this round. The student that judges every option won only about half of the programs it was training on. So its results on new programs may show too little training instead of a limit. It also learns about far more moments than the copying student: every state it meets, not one path per program.

- **Arms:** 512 programs with all best moves, and 512 programs copied, each with 6,400 updates instead of 1,600. Everything else stays, also the rates.
- **Runs:** the same seeds 0 to 7, so every long run is compared with its own short one.
- **Too little training was the limit** if the longer runs win more new programs of known families, with a paired 95% interval above zero.
- **Judging every option pays off with time** if the long judged student beats the long copying one in the same way. The main measure, new programs of a new family, is reported next to it.

## Results, second round

8 runs per arm, on a GPU with [a trainer that teaches all students at once](../../reports/behaviorgrad/fast.py). It was checked first: the four arms of the first round that it covers came out within 1.2 points of the recorded means, and 12 runs of this round that had finished on the CPU within 1.3 points. The other four CPU runs were stopped.

| Taught with | Updates | Programs it trained on | New programs, known families | New programs, new family |
|---|---:|---:|---:|---:|
| 512 programs, all best moves | 1,600 | 56.7 | 44.4 | 13.4 |
| 512 programs, all best moves | 6,400 | 83.7 | **52.3** | 8.9 |
| 512 programs, copy | 1,600 | 70.1 | 42.2 | 12.2 |
| 512 programs, copy | 6,400 | 97.6 | 41.3 | 10.4 |

| Paired comparison (95% interval) | New programs, known families | New programs, new family |
|---|---|---|
| All best moves, 6,400 against 1,600 updates | **+7.9** (+4.7 to +11.1) | -4.5 (-9.9 to +0.9) |
| Copy, 6,400 against 1,600 updates | -0.9 (-3.8 to +2.1) | -1.9 (-6.7 to +2.9) |
| All best moves against copying, 6,400 updates | **+11.0** (+5.9 to +16.1) | -1.5 (-4.1 to +1.1) |

- **Too little training was the limit** for the student that judges every option. Not for the one that copies: it learns its own programs almost by heart and wins no more new ones.
- **Judging every option pays off with time** on new programs of known families.
- **On a new family neither more training nor better signals help.** That is the open problem.
