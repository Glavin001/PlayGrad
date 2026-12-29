# Does a student learn a whole program better if it is shown every step?

A **step** is one decision of a program: `min`, `max`, `abs`, an `if`, or how often one number fits into another (`//`, `%`). For every step the language writes down four things: the result, every option with its result, which numbers each option read, and the slope for each of these numbers. [`behaviorgrad/record.py`](../../behaviorgrad/record.py) does this while the program runs, without extra runs.

The student works through the steps by itself, writes every result into its own memory, and reads it from there later. It has three parts: Look, Calculate and Choose. See the top of [`behaviorgrad/steps.py`](../../behaviorgrad/steps.py).

Everything here is made by [`reports/behaviorgrad/steps.py`](../../reports/behaviorgrad/steps.py).

## Protocol, written before the runs

**Programs.** `shortest` and `align` were used while building. The other six were written afterwards, in [`programs/tables.py`](../../behaviorgrad/programs/tables.py), and no student had been taught any of them when this was committed.

| Program | What it calculates | Steps | Larger, never taught |
|---|---|---:|---|
| `shortest` | Shortest way over 7 places and 21 roads | 6 | 10 places |
| `align` | Match two rows of 5 numbers in order | 75 | Rows of 8 |
| Best stretch | The run of neighbours with the largest sum, 10 numbers | 20 | 15 numbers |
| Project | When is everything done, if tasks wait for others? 8 tasks | 15 | 12 tasks with other rules for who waits for whom |
| No neighbours | Pick numbers with the largest sum, never two neighbours, 10 numbers | 10 | 15 numbers |
| Matrix chain | Cheapest order to multiply 5 matrices | 10 | 7 matrices |
| Income tax | Four brackets, with `if` | 7, of which 2 to 5 are used in one run | none |
| Knapsack | 5 things with fixed weights, room 9 | 50 | 7 things, room 12 |

**Students.** Each learns from the same 10 or 50 runs with random inputs, 10 trainings each (seeds 10 to 19).

| Student | Is shown |
|---|---|
| Today | What `bg.teach` did before this study: a network of two layers of 64 that says the result at once, taught by results and, unless the result jumps, their gradient |
| Result | Works in steps, but is shown only the final result |
| Steps | The result of every step |
| Steps, options | and every option |
| Reads | The final result, and which numbers every option read |
| Steps, reads | |
| Steps, options, reads | |
| **All four** | and the slopes. This is `bg.teach(rule, guide="steps")` |
| One network | All four, but one network answers all three questions |

- **Error:** average distance from the right result on 1,000 new inputs, divided by the standard deviation of the results. 0 is perfect, a constant answer gets about 0.8.
- **Same for all students that work in steps:** 3,000 updates with all runs at once (64 at most), learning rate 0.01 falling to 0. Set on `shortest` and `align` with seeds 100 to 103.

**Predictions:**

1. `shortest` and `align` with 10 runs: error below 0.05 in at least 9 of 10 trainings.
2. Without "which numbers were read": above 0.5 on both.
3. New programs with 50 runs: mean error below 0.10 in at least 4 of 6.
4. The slopes lower the mean error in at least 4 of 6, and raise it by more than 10% in at most 1.
5. Larger than taught, with 10 runs: 10 places below 0.25, rows of 8 below 0.10.
6. One network is as good as three parts on the sizes taught (below 0.05 on `shortest` and `align` in at least 9 of 10), and worse on larger inputs of both.
7. Knapsack fails. Look learns places that follow a straight-line formula of step and option, such as `[i-1, j]`. A place that depends on a weight does not. `bg.report(knapsack)` says so before any training.

**Decision:** the new student becomes the default of `bg.teach` if 1 and 3 hold. If prediction 6 is wrong and one network is as good on larger inputs too, one network replaces the three parts, because it is simpler.

**Changed since the plan, before these runs:**

- **A line that an earlier `if` changes counts as one line for every answer.** Example: `rate = .1 if x < 10 else .3`, later `x * rate`. Without this the student got the same question twice with two right answers. Up to 12 different answers are kept apart. Beyond that `bg.report` names the line.
- **Look may tell the first 6 options, and the first 6 times that a line runs, apart by name.** That costs a little in the loss, and so does a formula in Calculate that uses the number of the step. This cost falls to 0 after 60% of the updates. On `align` with rows of 8 it lowered the error from 0.04 to 0.37 before to about 0.01.
- **`align` reads places outside the table as infinity**, `bg.table(outside=bg.INF)`. The plan left them out with `if k in near`. Then the options at the border would change their number.
- **A different knapsack was tried while building** (weights 3, 1, 4, 2, 6, room 10). It failed as predicted: 0.40 with 10 and with 50 runs. The one measured here has other weights.

## Results

1,440 trainings with the code of commit `d52c405`, none failed. 32 processor cores for 27.7 minutes, about $0.87 (calculated, not read from the bill). Every number is the mean of 10 trainings.

**10 runs of the program**

| Program | Today | Result | Steps | Steps, options | Reads | Steps, reads | Steps, options, reads | **All four** | One network |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortest` | 1.73 | 1.40 | 1.38 | 0.92 | 1.47 | 0.061 | 0.014 | **0.006** | 0.009 |
| `align` | 1.67 | 1.44 | 7.49 | 1.58 | 2.67 | 0.022 | 0.010 | **0.006** | 0.015 |
| Best stretch | 1.00 | 0.96 | 3.27 | 1.37 | 1.10 | 0.015 | 0.007 | **0.004** | 0.006 |
| Project | 0.48 | 1.04 | 1.17 | 1.07 | 1.20 | 0.13 | 0.004 | **0.002** | 0.007 |
| No neighbours | 0.61 | 1.17 | 1.10 | 0.86 | 1.61 | 0.016 | 0.006 | **0.004** | 0.005 |
| Matrix chain | 0.56 | 0.94 | 1.04 | 45.90 | 0.78 | 0.039 | 0.019 | **0.005** | 0.009 |
| Income tax | 0.16 | 1.11 | 0.34 | 0.20 | 1.47 | 0.091 | 0.085 | **0.023** | 0.18 |
| Knapsack | 0.41 | 0.80 | 0.59 | 0.50 | 1.46 | 0.17 | 0.17 | **0.17** | 0.008 |

**50 runs**

| Program | Today | Result | Steps | Steps, options | Reads | Steps, reads | Steps, options, reads | **All four** | One network |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortest` | 1.27 | 1.33 | 0.58 | 0.64 | 1.85 | 0.025 | 0.010 | **0.005** | 0.007 |
| `align` | 1.08 | 1.17 | 0.85 | 0.52 | 1.01 | 0.019 | 0.007 | **0.004** | 0.012 |
| Best stretch | 0.44 | 0.49 | 0.12 | 0.10 | 0.93 | 0.007 | 0.002 | **0.002** | 0.004 |
| Project | 0.18 | 0.85 | 0.90 | 0.86 | 2.38 | 0.012 | 0.002 | **0.001** | 0.005 |
| No neighbours | 0.25 | 0.84 | 0.24 | 0.22 | 0.15 | 0.013 | 0.004 | **0.003** | 0.004 |
| Matrix chain | 0.19 | 0.50 | 0.31 | 0.42 | 0.48 | 0.013 | 0.007 | **0.003** | 0.005 |
| Income tax | 0.024 | 1.03 | 0.079 | 0.031 | 1.11 | 0.003 | 0.001 | **0.001** | 0.001 |
| Knapsack | 0.14 | 0.32 | 0.41 | 0.41 | 1.46 | 0.17 | 0.17 | **0.17** | 0.008 |

**Larger inputs than taught, 10 runs.** Today's student cannot be asked about another size.

| Program | Result | Steps | Steps, options | Reads | Steps, reads | Steps, options, reads | **All four** | One network |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `shortest` | 1.96 | 4.22 | 4.21 | 2.68 | 0.18 | 0.044 | **0.039** | 6.26 |
| `align` | 2.15 | 87.65 | 5.02 | 2.91 | 0.033 | 0.014 | **0.009** | 3.75 |
| Best stretch | 0.90 | 4.52 | 2.73 | 1.22 | 0.019 | 0.015 | **0.007** | 1.96 |
| Project | 2.82 | 2.45 | 7.99 | 2.93 | 0.14 | 0.076 | **0.030** | 5.63 |
| No neighbours | 3.05 | 2.03 | 8.98 | 2.67 | 0.026 | 0.024 | **0.014** | 7.21 |
| Matrix chain | 1.12 | 1.42 | 18,338 | 1.00 | 0.071 | 0.033 | **0.011** | 2.11 |
| Knapsack | 1.61 | 1.43 | 1.20 | 1.62 | 0.55 | 0.55 | **0.55** | 4.66 |

**Every single training:** with 50 runs, all 70 trainings on the seven programs without knapsack stayed below 0.01. The worst had 0.007. Of today's, 10 of 70 were below 0.05, all of them on income tax. With 10 runs it was 69 of 70 below 0.05, and the last one had 0.10 (income tax).

| Prediction | Came true? |
|---|---|
| 1. `shortest` and `align` below 0.05 with 10 runs | **Yes**, 20 of 20 |
| 2. Above 0.5 without "which numbers were read" | **On average yes, in single trainings not always.** With results and options of every step, 1 of 10 trainings on each program learned it anyway (0.04 and 0.07). With 50 runs, 2 of 10 got below 0.1 on `shortest` and 5 of 10 on `align` |
| 3. New programs below 0.10 with 50 runs | **Yes**, 5 of 6, all five below 0.004 |
| 4. Slopes lower the error | **Yes**, by 34% to 57% on 5 of 6. No difference on knapsack |
| 5. Larger than taught | **Yes**, 0.039 for 10 places, 0.009 for rows of 8 |
| 6. One network is as good on the taught size, worse on larger inputs | **Yes**, below 0.05 in 20 of 20, but 6.3 and 3.7 on larger inputs |
| 7. Knapsack fails | **Yes**, 0.17 with 10 and with 50 runs, and `bg.report` says so before training |

**Decision:** 1 and 3 hold, so `bg.teach(rule)` now teaches step by step. If `bg.report` names a line that cannot be learned that way, it teaches as before.

**Limits, and what speaks against this student:**

- **On knapsack one network is far better:** 0.008, against 0.17 for the three parts and 0.14 for `bg.teach` as before (50 runs). It can learn a place that depends on a weight. On larger inputs it fails there too (4.7). For lines that Look cannot learn, one network could be the better way out. This is one program, so it is not built in.
- **The student is told the list of steps.** It learns what to do in each, not which step comes next.
- **All programs are small,** 6 to 75 steps, and the inputs are drawn at random from their ranges.

**What came next:** the same student on tasks that language models get wrong, made exact and proven for every size asked about: [language-models.md](language-models.md).
