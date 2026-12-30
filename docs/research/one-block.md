# Does the gradient let a network learn a simulator step from far fewer runs?

This is the test for item 2c of the [roadmap](../roadmap.md). A step of a program is **one block without a simple formula**: a step of a physics simulator with drag and collisions. We get its result and its gradient, but no finer steps, so a network has to learn it. The question: does the gradient let **the same network** learn that step from far fewer runs, and stay accurate over simulations 10 times as long?

**Status: built, not measured.** The owner has to confirm the [marks](#proposed-marks) first. Until then no student has been asked at 10 times the length.

## Why this test

The first version of item 2c used formulas with K unknown weights. Building it showed that it mostly confirms a count: with 100 weights, 106 lessons without the gradient against 5 with it. The formula found is exact, so it holds at every length however it was found, and finer steps do the same job as the gradient. Hardly any network learning was tested. The owner chose this sharper test instead. What was seen of the first version is [below](#the-first-version-as-a-small-check).

## The program

Ordinary Python that calls a block ([`simulators.py`](../../behaviorgrad/programs/simulators.py)):

```python
move = bg.outside(simulator)

@bg.rule
def simulate(start, push):
    state = start
    for t in range(n):
        state = move(*state, *[push[t, i] for i in range(N)])
    return state[0]
```

`bg.outside` is new ([`outside.py`](../../behaviorgrad/outside.py)). The library normally cuts a program at every `min`, `max` and `if`. Here it records the block as one step: every number that comes out is one formula, with its value and its slope for every number that goes in.

**Why not simply take finer steps?** With a program of your own you could, and should. With a compiled physics engine, a library or a service that returns results and derivatives you can't: there is no Python inside to record. Our blocks are stand-ins for that. We did write their inside ourselves, but no student sees it.

| Block | One step | Numbers in, out |
|---|---|---|
| **springs** (the test) | N balls in a row between two walls. Each hangs on a spring, is pushed, and slowed by the air in proportion to speed and to its square. Balls and walls that touch push each other apart with a stiff, damped spring | 3N, 2N. N = 1, 2, **4** |
| **tanks** (second block, chosen in advance) | N water tanks in a row. Each is filled, runs out through a hole by the square root of its level, partly into the next one, and spills over its rim | 2N, N. N = 2, **6**, 12 |
| balls (no mark) | As springs, but with instant bounces | 3, 2. N = 1 |

The marks are for springs with N = 4 and tanks with N = 6. Both have 12 numbers in. One step of the program is 10 small time steps inside the block. Masses, springs, drag, holes and widths are drawn anew for every seed, and nobody tells them to a student.

**A change made while building:** the test block was first *balls*, with instant bounces. At N = 4 the error was still 0.5 with 16 runs (more were not tried), and at N = 1 the gradient did not help: 0.13 with it and 0.14 without at 64 runs, 0.25 and 0.08 at 256 runs, in a first trial. *Springs* replaced it. **So the test block was chosen knowing that the gradient is of more use there.** *Balls* stays in the measurement, and its result will be reported next to the others.

### What the gradient is at a collision

It is the exact derivative of the block, as automatic differentiation gives it. Nothing is smoothed, and nothing is left out.

- **springs:** the force starts from zero at contact, so the result has no jump, but the slope changes suddenly. The slope is right for the contacts that happened. It does not say that another contact is close.
- **tanks:** the same at the rim.
- **balls:** the result jumps. The slope belongs to the bounce that happened, and says nothing about its timing or about the size of the jump.

The table of results counts how many of the lessons contain a collision or a spill.

## The simulators alone, without any student

`python reports/behaviorgrad/one_block.py check`, average of the seeds 20 to 23. Only this looks at 50 steps before the marks are confirmed, and it involves no student.

| Block | Numbers in | Steps with a collision | Difference of 0.001 at the start, after 50 steps: median | Runs still apart by more than 0.01 | States outside of the practised range, 50 steps | Best straight line: 5, 25, 50 steps | No change, 50 steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| springs, N = 4 | 12 | 72% | 1e-04 | 2.8% | 0.09% | 0.40, 0.42, 0.42 | 1.32 |
| tanks, N = 6 | 12 | 70% | 0e+00 | 0.0% | 0.11% | 0.22, 0.24, 0.24 | 1.95 |
| springs, N = 1 | 3 | 21% | 9e-06 | 0.0% | 0.02% | 0.39, 0.46, 0.48 | 1.40 |
| springs, N = 2 | 6 | 41% | 1e-05 | 0.8% | 0.06% | 0.40, 0.43, 0.43 | 1.40 |
| tanks, N = 2 | 4 | 19% | 0e+00 | 0.0% | 0.04% | 0.13, 0.14, 0.13 | 1.53 |
| tanks, N = 12 | 24 | 93% | 0e+00 | 0.0% | 0.21% | 0.27, 0.30, 0.30 | 1.84 |
| balls, N = 1 | 3 | 17% | 0e+00 | 0.0% | 0.02% | 0.41, 0.41, 0.41 | 1.28 |

- **Not chaotic:** a small difference at the start shrinks. In springs with N = 4, 2.8% of the runs still differ by more than 0.01 after 50 steps, probably because one of the two just misses a collision.
- **Practice covers long runs:** at most 0.2% of the states in runs with 50 steps have a number outside of what 2,048 practice runs contain. So a failure at 10 times the length comes from errors that add up, not from new situations. With few practice runs the range is smaller, and that is part of the question.

## The students

All practise the same runs with 5 steps. All have the same network for each number that comes out: two layers of 64. All get 3,000 updates with at most 64 runs each, the same first weights and the same list of steps.

| Student | What it is shown |
|---|---|
| **1. gradient** | What goes into the block, what comes out, and the slope of each number that comes out for each that goes in |
| **2. no gradient** | The same without the slopes |
| **3. wrong gradient** | The same as 1 with the opposite sign |
| **2b. no gradient, same time** | The same as 2, with 2.15 times as many updates. That is how much longer a training with the gradient takes |
| 1 and 2 with default `bg.teach` | The same, but the library may also look for a simple rule for the block, with the same kinds of formulas for both |

**Networks only for the block.** In students 1, 2, 2b and 3, rules may only say which numbers go into the block and copy the start. For these four that is the same (`simple="inside"`, new), so the search for rules can't decide the comparison. The block itself is always learned by a network. A network that also has to learn where to look fails on longer inputs for other reasons, which would hide the answer.

### Tuning

6 settings for each student: with a gradient, 3 learning rates × 2 weights of the gradient term. Without, there is no such weight, so 6 learning rates. Seeds 20 and 21, 32 and 128 runs, 1 and 5 times the length. The lowest average error (geometric mean) wins.

| Block | Student | Chosen: learning rate, weight | Its error | Range of the 6 |
|---|---|---|---:|---:|
| springs | gradient | 0.003, 0.1 | 0.26 | 0.26 to 0.33 |
| springs | no gradient | 0.01 | 0.37 | 0.37 to 0.38 |
| springs | wrong gradient | 0.003, 0.1 | 1.25 | 1.25 to 4.6 |
| tanks | gradient | 0.03, 1 | 0.025 | 0.025 to 0.035 |
| tanks | no gradient | 0.03 | 0.061 | 0.061 to 0.086 |
| tanks | wrong gradient | 0.003, 0.1 | 0.52 | 0.52 to 0.60 |

Balls uses the settings of springs. Student 2b and the default students use those of their counterpart. The first trials also gave the student without a gradient weight decay (0.03, 0.3 and 1). It lowered the error by at most about 11%, or made it worse, so it is not part of the tuning.

## What counting predicts

Without the gradient a step gives **1** number for each number that comes out. With it, it gives **1 + d**, where d is how many numbers go in. If a network could use every slope as well as a result, it would need 1 + d times fewer runs, and not more.

| Block | d | At most by counting |
|---|---:|---:|
| springs, N = 1, 2, 4 | 3, 6, 12 | 4, 7, **13** |
| tanks, N = 2, 6, 12 | 4, 12, 24 | 5, **13**, 25 |

So a factor of 10 at d = 12 asks the network to use 75% of what the slopes contain. A factor well above 1 + d would show more than counting. A factor far below it shows that slopes teach a network less than the same number of results. The report gives factor / (1 + d).

## The same computing time

Two cases, because it depends on what takes the time.

**(a) The training takes the time.** Then the student without the gradient may train longer: student 2b.

**(b) The simulator takes the time.** Then the gradient has to be paid for. Time for one step with all slopes, divided by the time without (`one_block.py cost`, one core, 4,096 steps at once):

| Block | Numbers in, out | Slopes forwards | Slopes backwards | By trying out each number |
|---|---:|---:|---:|---:|
| springs, N = 4 | 12, 8 | 25.5 | 30.0 | 13 |
| tanks, N = 6 | 12, 6 | 30.5 | 12.9 | 13 |
| springs, N = 1 | 3, 2 | 19.2 | 17.3 | 4 |
| springs, N = 2 | 6, 4 | 19.9 | 12.8 | 7 |
| tanks, N = 2 | 4, 2 | 5.8 | 6.1 | 5 |
| tanks, N = 12 | 24, 12 | 48.5 | 13.2 | 25 |
| balls, N = 1 | 3, 2 | 17.9 | 18.2 | 4 |

"By trying out each number" is the way that always works: run the simulator once more for each number that goes in. **This case is as good as decided by arithmetic.** All slopes cost about 13 times a plain step at d = 12, and by counting they are worth at most 13 times. So in case (b) the gradient can at best break even. We expect it to lose. It would only win with a simulator whose slopes are much cheaper than ours, for example if it calculates them anyway. No extra trainings are needed for (b): the factor is divided by the lowest cost in the table.

## Error, limit, runs needed

- **Error:** the average distance from the right state, for each number of the state divided by its standard deviation, then averaged. Over the whole path and all 200 new runs. The error at the end of the path is saved too.
- **Limit:** half the error of the **best straight line** on the same questions. The line is fitted to 20,000 steps of the same simulator. It is a baseline that needs no network, so an error above it means that nothing worth having was learned. The limit is about 0.21 for springs with N = 4 and 0.12 for tanks with N = 6. An error of 0.05 at 10 times the length was out of reach for every student in springs. All tables also give the factor for half of this limit.
- **Runs needed:** for each training seed, the number of runs from which on the error stays below the limit. Tried are 1, 2, 4, 8, … 2,048. In between, a straight line on logarithmic scales.
- **Factor:** runs needed without the gradient divided by runs needed with it, for each seed. If student 2 never gets there, 2,048 is used, so the factor is a lower bound. If only student 1 fails, the same the other way round. If a student is below the limit with a single run, 1 is used.

## Proposed marks

**To be confirmed by the owner.** The factors 10 and 3 are the owner's. The rest is a proposal.

For **springs, N = 4** (12 numbers in), networks only, at **10 times the length** (50 steps), limit: half the error of the best straight line, 10 trainings:

| Outcome | When | What we then say |
|---|---|---|
| **Mark met** | Factor of at least 10 in at least 9 of 10 trainings | "The gradient lets the same network learn a simulator step from 10 times fewer runs", for the blocks where it holds |
| **Below 3** | The median factor is below 3 | We stop calling the gradient the main advantage, and focus on showing steps |
| **In between** | Everything else | "The gradient helps by a factor of X", with the number. No 10, and the gradient is not called the main advantage |
| **No answer** | In at least 5 of 10 trainings neither student 1 nor 2 gets below the limit | The test did not answer the question. No claim, and no change of the limit afterwards |

- **Tanks, N = 6**, is judged by the same table. If the two blocks differ, **springs decides about the stop rule**, and the claim is made for each block separately. If springs is met and tanks is not, we don't say "10 times" in general.
- **Wrong gradient:** with 128 runs, at 10 times the length, at least twice the error of student 2, in at least 9 of 10 trainings, for both blocks. If not, the student does not really use the slopes, and a result for student 1 would mean little.
- **Same computing time, no mark:** (a) and (b) are reported next to the factor, with the same words for above 1 and below 1. If the gradient loses in (b), the claim says "fewer runs", never "less computing".
- **Everything else has no mark:** other sizes, balls, default `bg.teach`, the error at 1 and 5 times the length and at the end.

## Seeds

- **Building:** 20 and 21 for students, 20 to 23 for the simulators alone, 21 in the tests.
- **Measurement:** 100 to 109 for the two blocks with marks, 100 to 104 for the others. Simulator, runs and first weights all come from the seed.

## What was looked at while building

Only 1 and 5 times the length, two trainings each (seeds 20 and 21). Error over the whole path at **5 times** the length, median:

| Block | Limit | Student | 8 runs | 32 | 128 | 512 | 2,048 | Runs needed, each seed |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **springs, N = 4** | 0.22 | gradient | 0.777 | 0.425 | 0.234 | 0.150 | 0.135 | 142, 179 |
| | | no gradient | 0.619 | 0.500 | 0.325 | 0.159 | 0.118 | 261, 298 |
| | | no gradient, same time | 0.633 | 0.500 | 0.328 | 0.169 | 0.104 | median 304 |
| | | wrong gradient | | 2.953 | 0.858 | | | |
| | | gradient, default `bg.teach` | 0.749 | 0.405 | 0.234 | 0.150 | 0.135 | median 160 |
| | | no gradient, default `bg.teach` | 0.619 | 0.500 | 0.325 | 0.159 | 0.118 | median 280 |
| **tanks, N = 6** | 0.06, 0.21 | gradient | 0.085 | 0.040 | 0.017 | 0.012 | 0.010 | 8, 8 or fewer |
| | | no gradient | 0.203 | 0.098 | 0.036 | 0.017 | 0.013 | 74, 9 |
| | | no gradient, same time | 0.215 | 0.100 | 0.037 | 0.016 | 0.009 | median 44 |
| | | wrong gradient | | 0.580 | 0.420 | | | |
| | | gradient, default `bg.teach` | 0.074 | 0.034 | 0.016 | 0.011 | 0.009 | 8 or fewer |
| | | no gradient, default `bg.teach` | 0.203 | 0.098 | 0.036 | 0.017 | 0.013 | median 42 |
| springs, N = 1 | 0.22 | gradient / no gradient | 0.172 / 0.263 | 0.088 / 0.131 | 0.075 / 0.067 | 0.068 / 0.063 | 0.077 / 0.060 | 8 or fewer / 10 |
| springs, N = 2 | 0.23 | gradient / no gradient | 0.467 / 1.025 | 0.219 / 0.362 | 0.129 / 0.135 | 0.113 / 0.101 | 0.109 / 0.096 | 31 / 61 |
| tanks, N = 2 | 0.07 | gradient / no gradient | 0.009 / 0.024 | 0.003 / 0.006 | 0.002 / 0.004 | 0.002 / 0.004 | 0.001 / 0.004 | 8 or fewer, both |
| tanks, N = 12 | 0.20 | gradient / no gradient | 0.165 / 0.466 | 0.074 / 0.186 | 0.032 / 0.092 | 0.023 / 0.043 | 0.020 / 0.021 | 8 or fewer / 30 |
| balls, N = 1 | 0.24 | gradient / no gradient | 0.406 / 0.504 | 0.290 / 0.769 | 0.292 / 0.162 | 0.291 / 0.179 | 0.286 / 0.187 | never / 87 |

| Factor at 5 times the length | Median | Each seed | Counting allows |
|---|---:|---:|---:|
| **springs, N = 4** | **1.8** | 1.8, 1.7 | 13 |
| **tanks, N = 6** | **5.0** | 8.9, at least 1.1 | 13 |

At 1 times the length it is 2.6 and 5.1. In plain words:

- **The gradient helps with few runs, by much less than counting allows.** On springs with N = 4 the network uses about a seventh of what the slopes contain.
- **With many runs it can get worse.** On springs the student without the gradient is better from 128 (N = 1), 512 (N = 2) or 2,048 runs (N = 4) on. The weight of the gradient was tuned at 32 and 128 runs, so with many runs another weight may be better.
- **With instant bounces it hurts.** On balls the student with the gradient never gets below the limit.
- **Longer training without the gradient does not catch up** with few runs. So in case (a) the gradient keeps its factor.
- **In case (b) it loses.** The gradient costs about 13 plain steps, and saves a factor of 2 to 9.
- **The default student is no different.** The library finds no simple rule for the whole block, as intended.

In tanks both students were sometimes below the limit already with the fewest runs tried, 8. That hides the factor. The measurement therefore starts at 1 run.

## Predictions

Written before the measurement.

| What | Prediction | How likely |
|---|---|---:|
| springs, N = 4: factor of at least 10 in 9 of 10 | **not met** | 99% |
| springs, N = 4: median below 3, the stop rule | **yes**, about 2 | 90% |
| tanks, N = 6: factor of at least 10 in 9 of 10 | **not met**. Single trainings may get there | 97% |
| tanks, N = 6: median between 3 and 10 | yes, about 5 | 75% |
| Wrong gradient at least twice as bad as none, both blocks | yes | 85% |
| Error at 10 times the length | at most 20% higher than at 5 times | 85% |
| Case (b), simulator takes the time | the gradient loses in both blocks | 97% |
| balls: the gradient helps | no | 85% |

**So the mark of 10 will almost certainly not be met, and the stop rule will most likely apply.** The building runs already show it. The measurement would confirm it with ten new seeds and at 10 times the length. It is not expected to change the answer.

## The measurement

1,320 trainings, each once:

```bash
python reports/behaviorgrad/one_block.py run  block.jsonl     # --part 0/32 splits the work, a stopped run goes on where it was
python reports/behaviorgrad/one_block.py show block.jsonl
```

The two blocks with marks: 10 seeds, students 1, 2 and 2b with 12 numbers of runs, the two defaults with 6, the wrong gradient with 3. The other five: 5 seeds, students 1 and 2, 6 numbers of runs.

## The first version, as a small check

This is not the test. One training each, seed 20, only 1 and 5 times the length, and it stays at that. The program picks the best of three options, each a sum of K numbers with unknown weights plus a product ([`scores.py`](../../behaviorgrad/programs/scores.py)). Error at 1 and 5 times the length:

| K | Student | 1 run | 5 runs | 10 runs | 50 runs |
|---:|---|---:|---:|---:|---:|
| 10 | gradient | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| 10 | no gradient | 0.95, 3.6 | 0, 0 | 0, 0 | 0, 0 |
| 10 | finer steps, no gradient | 0.33, 0.37 | 0, 0 | 0, 0 | 0, 0 |
| 10 | results only | 0.86, 3.1 | 0.99, 1.9 | 1.8, 4.1 | 1.4, 4.8 |
| 100 | gradient | 0, 0 | 0, 0 | 0, 0 | 0, 0 |
| 100 | no gradient | 0.92, 3.5 | 1.2, 3.9 | 1.4, 4.0 | 0, 0 |
| 100 | finer steps, no gradient | 0.38, 0.49 | 0, 0 | | |

0 means below 0.00001. Empty: not tried. Without the gradient our search needs K + 6 lessons, and a run gives 5 for each option: exactly the count. Finer steps do as well as the gradient from 2 runs on. `python reports/behaviorgrad/many_weights.py` repeats it.
