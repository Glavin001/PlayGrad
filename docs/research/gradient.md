# Does the gradient of winning teach better than rewards and best moves?

The gradient of a move is the win value if this move is made now, minus the win value of the state. The win value is the average of 0.97 ^ (moves until the win) for the student as it plays now. [`behaviorgrad/gradient.py`](../../behaviorgrad/gradient.py) calculates it exactly from the program.

Everything here is made by [`reports/behaviorgrad/gradients.py`](../../reports/behaviorgrad/gradients.py).

## First comparison: three small worlds

### Protocol, written before the runs

| World | What it tests | States |
|---|---|---:|
| `MakeTool` | A tool from raw material, where a wrong move loses the game | 106 |
| `Deliver` | A reward machine with three stages and chance | 24 |
| `Doors` | The student sees less than the solver: it has to read a note before it chooses | 24 |

| Student | Learns from |
|---|---|
| PPO | Its own games and a reward of 1 for winning, with 0.97 per move |
| Best moves | What `bg.teach` teaches by default: all best moves of a perfect player, and which moves are allowed |
| Gradient | `bg.teach(..., guide="gradient")`: 8 updates for each gradient, with a step of the same size in every state |
| Plain gradient | The bare derivative of the win value, 1 update for each gradient |

- **Same for all:** the network (two layers of 64), Adam, the limit of 100 moves per game, and the 1,000 test games. PPO has a second network of the same size for its value estimate.
- **Settings:** learning rates 0.001, 0.003 and 0.01, for PPO also 8 or 64 games per batch. Each world and student gets the setting with the best median on seeds 100 to 102. The results come from seeds 10 to 19.
- **Done:** 95% of the 1,000 test games won, in two tests in a row. A run ends at the latest after 1,000,000 simulated moves or 20,000 updates.
- **Counted:** every simulated move of the program, including those for listing its states. Test games are not counted, for nobody.
- **Better** means better in at least 9 of the 10 runs with the same seed.

**The work stops here and the result is shown if** the gradient does not need fewer simulated moves than PPO in all three worlds, or does not win more games than best moves in `Doors`.

**Changed since the plan, before these runs.** On `Adder` the student had 79% of the best possible win value after 2,000 updates and 90% after 8,680, and hardly improved any more. The gradient was right, but the step was not: it multiplies the odds, and where the student was sure of a wrong answer the right one had odds of almost 0. Odds below 0.1% now count as 0.1% when the target is calculated, and the learning rate of `bg.teach` with the gradient is 0.01 and not 0.003. This was chosen on seeds 0 to 4 of five worlds, including the three above.

### Result

10 runs each. Median, with the lowest and highest in brackets, until 95% of the test games are won.

| World | Student | Setting | Runs that got there | Simulated moves | Updates | Games won at the end |
|---|---|---|---:|---:|---:|---:|
| `MakeTool` | PPO | rate 0.01, 8 games | 10 of 10 | 938 (723 to 1,270) | 44 | 100% |
| | Best moves | 0.01 | 10 of 10 | 1,792 (1,773 to 1,818) | 40 | 100% |
| | **Gradient** | 0.01 | 10 of 10 | **558** | 16 | 100% |
| | Plain gradient | 0.01 | 10 of 10 | **558** | 2 | 100% |
| `Deliver` | PPO | 0.01, 8 games | 10 of 10 | 2,456 (1,594 to 3,024) | 56 | 100% |
| | Best moves | 0.01 | 10 of 10 | 1,402 (1,375 to 2,982) | 40 | 100% |
| | **Gradient** | 0.01 | 10 of 10 | **140** | 24 | 100% |
| | Plain gradient | 0.01 | 10 of 10 | **140** | 13 | 100% |
| `Doors` | PPO | 0.01, 64 games | 10 of 10 | 2,043 (498 to 2,953) | 84 | 100% |
| | Best moves | 0.001 | 0 of 10 | | | 50% (49 to 52) |
| | **Gradient** | 0.01 | 10 of 10 | **24** | 40 | 100% |
| | Plain gradient | 0.01 | 10 of 10 | **24** | 14 | 100% |

- **The gradient needs fewer simulated moves than PPO** in 30 of 30 runs: 1.7 times fewer in `MakeTool`, 18 times in `Deliver`, 85 times in `Doors`. All its moves go into listing the states once. After that, every new gradient costs calculation and no moves.
- **It wins more than best moves in `Doors`** in 10 of 10 runs.
- **The sized step does not help here.** The plain gradient got there with fewer updates in all three worlds. Untrained students win now and then in these worlds, so the plain gradient is not small.
- **In seconds there is no difference.** Every run takes 3 to 6 seconds, most of it for compiling.
- Updates are only comparable within a few: best moves are tested every 20 updates, the gradient every 8, the plain gradient every one, PPO after every batch.
- Tuning ran twice, because the first time I was editing the library at the same time. The 124 runs that both have in common gave the same result.

### Where the gradient step fails

A lock with 24 right moves in a row, where the right move changes at every step (0, 3, 2, 1, 0, …). It depends on what the student sees:

| The student sees | Learning rate | Gradient | Best moves |
|---|---:|---|---|
| Each position as its own input | 0.01 | Opens it after 24 to 32 updates | Not tried |
| The position as one number | 0.01 | 1 of 6 runs | 0 of 1 |
| The position as one number | 0.003 | 3 of 3 runs, 2,768 to 3,776 updates | 3 of 3 runs, 1,920 to 3,220 updates |

Larger steps, up to always taking the best move, and two other loss functions did not make it reliable either. So the hard part is to fit this pattern with a small network. `bg.teach` now waits for 500 rounds without progress, not 100, before it gives up. Its default learning rate still fails on this lock.

## Test 3: does the gradient of every building block teach?

### Protocol, written before the runs

- Every block of [`blocks.py`](../../behaviorgrad/blocks.py) with an input whose gradient exists and is not always 0. Chosen by calculation, not by hand.
- The usual small network learns the block from random inputs, in 1,500 updates with learning rate 0.003. The gradient term has weight 1. On seeds 100 to 102 of `trip`, `product`, `shortest` and `sort`, weights from 0.1 to 10 did about equally well.
- Three students: 50 results, 50 results with their gradients, and as many results as the second gets numbers: 50 x (1 + inputs).
- 10 runs each. Error: average distance from the right result on 4,000 new inputs, divided by the standard deviation of the results.
- **Passed for a block if** the second student has a smaller error than the first in at least 9 of 10 runs. The third is only reported.

### Result

Error on new inputs. 0 is perfect, about 0.8 is what a constant answer gets.

| Block | Inputs | 50 results | 50 results and gradients | Gradient better in | As many results as numbers |
|---|---:|---:|---:|---:|---:|
| subtract | 2 | 0.007 | 0.001 | 10 of 10 | 0.006 |
| add | 2 | 0.008 | 0.001 | 10 of 10 | 0.005 |
| multiply | 2 | 0.029 | 0.004 | 10 of 10 | 0.013 |
| negative | 1 | 0.004 | 0.000 | 10 of 10 | 0.003 |
| power | 1 | 0.032 | 0.002 | 10 of 10 | 0.030 |
| divide | 2 | 0.032 | 0.009 | 10 of 10 | 0.015 |
| remainder | 2 | 0.635 | 0.969 | 0 of 10 | 0.439 |
| whole division | 2 | 0.049 | 0.122 | 0 of 10 | 0.041 |
| whole sum | 2 | 0.014 | 0.003 | 10 of 10 | 0.007 |
| root | 1 | 0.007 | 0.001 | 10 of 10 | 0.005 |
| exponential | 1 | 0.003 | 0.000 | 10 of 10 | 0.002 |
| logarithm | 1 | 0.005 | 0.001 | 10 of 10 | 0.004 |
| waves | 1 | 0.101 | 0.044 | 9 of 10 | 0.076 |
| squash | 1 | 0.002 | 0.000 | 10 of 10 | 0.001 |
| size | 1 | 0.012 | 0.013 | 4 of 10 | 0.009 |
| smallest and largest | 2 | 0.019 | 0.024 | 2 of 10 | 0.014 |
| sort | 3 | 0.042 | 0.019 | 10 of 10 | 0.016 |
| python min and max | 3 | 0.102 | 0.045 | 10 of 10 | 0.031 |
| pick by condition | 2 | 0.064 | 0.077 | 5 of 10 | 0.036 |
| if else | 2 | 0.061 | 0.076 | 4 of 10 | 0.036 |
| and or not | 2 | 0.139 | 0.185 | 2 of 10 | 0.087 |
| same answer | 2 | 0.120 | 0.177 | 1 of 10 | 0.068 |
| answer as number | 2 | 0.133 | 0.159 | 3 of 10 | 0.070 |
| flags | 3 | 0.012 | 0.002 | 10 of 10 | 0.005 |
| one of | 2 | 0.459 | 0.376 | 9 of 10 | 0.320 |
| choice | 3 | 0.057 | 0.019 | 10 of 10 | 0.013 |
| sum of a row | 3 | 0.016 | 0.002 | 10 of 10 | 0.007 |
| lookup | 4 | 0.896 | 0.791 | 10 of 10 | 0.766 |
| assign and swap | 2 | 0.007 | 0.001 | 10 of 10 | 0.006 |
| write at a position | 5 | 0.578 | 0.502 | 10 of 10 | 0.517 |
| recursion | 2 | 0.153 | 0.029 | 10 of 10 | 0.095 |
| for loop | 4 | 0.302 | 0.024 | 10 of 10 | 0.022 |
| while with a limit | 2 | 0.612 | 0.967 | 0 of 10 | 0.409 |

**Passed: 23 of 33. Not passed: 10.** Two of these have a kink (`size`, which is the absolute value, and `smallest and largest`), with small errors either way. In the other eight the result jumps. The mean error is *higher* than with results alone wherever the result jumps: `//`, `%`, `if` on a comparison, flags made from comparisons, and a `while` that stops at a limit. The derivative is right in all these places. But it is 0 on both sides of a jump, and it does not contain the jump. A student that is told "the slope is 0 here" and has seen only 50 results learns the flat parts and gets the steps wrong. This is the same limit that [NablaEngine](https://github.com/sailab-ai/NablaEngine/blob/main/docs/engines.md) names for physics: its gradient does not see contacts that have not happened yet.

### When to leave the gradient out

How much of the change of a result is missing from its gradient can be calculated: take two random inputs, add up the slope along the straight line between them, and compare with the real change. In the 33 blocks above

- the gradient helps (better in at least 9 of 10 runs) in 23 of the 25 blocks where at most 1.1% is missing,
- it helps in none of the 8 blocks where 13.8% or more is missing.

**This rule was found on the results above, so it has to prove itself on programs it has not seen.** Written before the runs: 40 random programs of two blocks, one after the other. 50 runs of the program, 10 students each, seeds 10 to 19. The rule says: use the gradient if at most 5% is missing, otherwise results alone. Prediction: its mean error is lower than that of always using the gradient, and lower than that of always using results alone.

**Result: the rule is wrong.** Mean error over the 40 programs:

| | Mean error |
|---|---:|
| Always results alone | 0.407 |
| **Always the gradient** | **0.322** |
| The rule: gradient if at most 5% is missing | 0.335 |
| The better one of the two for every program | 0.302 |

The gradient still helps when 15% to 40% of the change is missing. It clearly hurts only in the four programs where more than 100% is missing.

<details><summary>All 40 programs</summary>

| Program | Left out by the gradient | 50 results | 50 results and gradients | Gradient better in |
|---|---:|---:|---:|---:|
| one of, then choice | 0.0% | 0.611 | 0.527 | 10 of 10 |
| fixed table, then choice | 0.0% | 0.737 | 0.634 | 9 of 10 |
| negative, then assign and swap | 0.0% | 0.019 | 0.002 | 10 of 10 |
| divide, then squash | 0.0% | 0.033 | 0.010 | 10 of 10 |
| size, then power | 0.0% | 0.052 | 0.007 | 10 of 10 |
| negative, then power | 0.0% | 0.071 | 0.012 | 10 of 10 |
| one of, then divide | 0.0% | 0.746 | 0.551 | 10 of 10 |
| flags, then divide | 0.0% | 0.289 | 0.088 | 10 of 10 |
| recursion, then divide | 0.0% | 0.445 | 0.185 | 10 of 10 |
| while with a limit, then divide | 0.1% | 0.243 | 0.061 | 10 of 10 |
| carry, then sort | 0.2% | 0.213 | 0.115 | 10 of 10 |
| divide, then recursion | 0.2% | 0.384 | 0.302 | 9 of 10 |
| while with a limit, then flags | 0.5% | 0.089 | 0.021 | 10 of 10 |
| size, then exponential | 0.8% | 0.044 | 0.009 | 10 of 10 |
| sort, then negative | 1.0% | 0.194 | 0.133 | 10 of 10 |
| negative, then size | 1.2% | 0.039 | 0.009 | 10 of 10 |
| multiply, then for loop | 1.4% | 0.588 | 0.290 | 10 of 10 |
| choice, then root | 1.7% | 0.518 | 0.279 | 10 of 10 |
| multiply, then negative | 1.8% | 0.238 | 0.124 | 10 of 10 |
| recursion, then logarithm | 1.9% | 0.523 | 0.274 | 9 of 10 |
| power, then for loop | 2.0% | 0.477 | 0.204 | 10 of 10 |
| for loop, then negative | 2.2% | 0.486 | 0.235 | 10 of 10 |
| for loop, then exponential | 3.0% | 0.503 | 0.280 | 10 of 10 |
| for loop, then recursion | 4.6% | 0.634 | 0.578 | 8 of 10 |
| write at a position, then waves | 4.6% | 0.815 | 1.146 | 0 of 10 |
| multiply, then power | 5.8% | 0.300 | 0.296 | 6 of 10 |
| remainder, then write at a position | 14.9% | 0.551 | 0.505 | 9 of 10 |
| recursion, then pick by condition | 15.8% | 0.455 | 0.268 | 10 of 10 |
| recursion, then pick by condition | 15.8% | 0.455 | 0.268 | 10 of 10 |
| and or not, then sum of a row | 17.6% | 0.238 | 0.111 | 10 of 10 |
| different answer, then pick by condition | 40.5% | 0.399 | 0.266 | 9 of 10 |
| if else, then and or not | 57.4% | 0.455 | 0.352 | 10 of 10 |
| if else, then whole sum | 100.0% | 0.199 | 0.184 | 6 of 10 |
| choice, then whole sum | 100.0% | 0.283 | 0.288 | 5 of 10 |
| assign and swap, then one of | 100.0% | 0.480 | 0.335 | 10 of 10 |
| and or not, then whole sum | 100.0% | 0.266 | 0.252 | 7 of 10 |
| recursion, then remainder | 112.5% | 0.792 | 0.905 | 2 of 10 |
| squash, then while with a limit | 224.0% | 0.629 | 0.729 | 2 of 10 |
| whole division, then while with a limit | 283.4% | 0.848 | 0.975 | 1 of 10 |
| assign and swap, then remainder | 418.9% | 0.951 | 1.077 | 1 of 10 |

</details>

**Second rule.** 100% is a limit that needs no tuning. Above it, the slope added up along a line is further from the real change than 0 is: the gradient is worse than no information. On the 40 programs above this rule has a mean error of 0.311, but it was found on them. Written before the runs: 40 new programs, drawn with another seed, same protocol. Prediction: use the gradient if at most 100% is missing, otherwise results alone, has a lower mean error than always using the gradient, and a lower one than always using results alone.

## Main measurement

### Protocol, written before the runs

| Task | Kind | Finished when |
|---|---|---|
| `Deliver`, `Doors` | Taken from the first comparison above, same protocol | 95% of 1,000 games won, in two tests in a row |
| `Adder` | Written addition of two-digit numbers, 1,110 possible moves | Same |
| `JustGo` | Cart that has to back away from the door first. No stage says so | Same |
| Recipe books | A new book every game. A fifth of all books is never used for training | 90% of 200 unseen books won within 1.2 times the fewest moves, in two tests in a row. Also reported: 200 longer books |
| `product` | a x b | Error on 4,000 new inputs after 50, 200, 1,000 and 5,000 runs of the program |
| `shortest` | Shortest way over 7 places and 21 roads | Same |

| Student | Games | Calculations |
|---|---|---|
| A | PPO, reward 1 for winning, 0.97 per move | Results |
| B | Best moves, as `bg.teach` teaches today | Results and the author's steps. `product` has none |
| C | **Gradient, sized step** | **Results and gradient** |
| D | Plain gradient | As many results as C gets numbers. And the same with batches that are larger by the same factor |

- **Same for all:** the network of the task. For books that is the reader of [the earlier study](behaviorgrad.md), for calculations two layers of 128.
- **Settings:** learning rates 0.001, 0.003 and 0.01, for PPO also 8, 64 and 512 games per batch, chosen on seeds 100 to 102. Calculations: for every number of runs on its own. Books: A and B keep the settings that were tuned for them in the earlier study.
- **Results** come from seeds 10 to 19. A run ends at the latest after 1,000,000 simulated moves, 20,000 updates or 10 minutes.
- Students are tested whenever their moves or updates have grown by 2%. Calculations get 4,000 updates.
- **Counted:** simulated moves, including those for listing states, updates and seconds. The runs take one processor core each, 30 at a time on a rented machine with 32.

**Predictions,** from the plan:

1. C beats A in simulated moves on all five games, and needs at most half as many (median).
2. C beats B on `Doors`. On the other four games there is no clear difference.
3. C beats A on both calculations at equal runs of the program. Against D there is no clear difference.
4. On `Adder` the gradient says nothing beyond the right answer for each column.

**Decision:** `guide="gradient"` becomes the default for games if predictions 1 and 2 hold and C needs at most 1.5 times the updates of B on the other four. Otherwise the default stays, and the guide says when to use the gradient.

**Known before the runs,** from trying out the script with seed 200: PPO won 17% of the `Adder` games after 462,227 moves with batches of 64 games, which is why 512 was added. The gradient finished `Adder` after 204,000 moves and 584 updates, `JustGo` after 99,405 and 48, books after 10,380 and 104. Best moves finished `JustGo` after 117,067 and 140, books after 8,477 and 180. The plain gradient finished `JustGo` after 18 updates.
