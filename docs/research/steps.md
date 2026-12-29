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
| Today | What `bg.teach` does today: a network of two layers of 64 that says the result at once, taught by results and, unless the result jumps, their gradient |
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
