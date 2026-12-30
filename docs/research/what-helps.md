# Which signal makes the student better?

The owner asked: if we switch the gradients off and leave everything else as it is, does the student get worse? Or does it only learn well because of the structure we give it? This belongs to item 6 of the [roadmap](../roadmap.md), which asks us to say what our student is told and the other one isn't.

**What "gradient" means here.** The gradient of the program: how much does the number that a step calculates change if one of the numbers it read changes a little? For `cost = best[i] + road` it is 1 for both. This can be switched off. Every network is also trained with a gradient of its own error. That is how training works, and it is always on.

## Protocol, written before the runs

**Always the same:** the network, the list of steps, the fixed numbers in formulas, the 50 runs of the program, the first weights, 3,000 updates. Only what the student is shown changes:

| Student | Result of the program | Result of every step | Every option, also those not taken | Which numbers were read | Gradient |
|---|---|---|---|---|---|
| Everything, the default of `bg.teach` | yes | yes | yes | yes | yes |
| No gradient | yes | yes | yes | yes | |
| Wrong gradient | yes | yes | yes | yes | with the opposite sign |
| No options | yes | yes | | yes | yes |
| No reads | yes | yes | yes | | yes |
| Only the result | yes | | | | |

- **Only the result** has all of the structure and none of the signals. It shows what the structure is worth alone.
- **Wrong gradient** shows whether the student uses what the gradient says. If the error stayed the same, the gradient would not matter.
- **Everything** and **no gradient** are also taught with 10 runs. With fewer runs the gradient could matter more.

**Programs:** one version for each of the 7 calculations of [the study on ordinary Python](natural.md): the one with `if` where there is one, otherwise the one with a list. The tax, matching and matrices have one version.

**Trainings:** 10 each, seeds 100 to 109. 560 in total.

**Error:** average distance from the right result on 1,000 new inputs, divided by the standard deviation of the right results. Also on larger inputs than taught, about 1.5 times the size.

**When we say that a signal helps:** without it, the error is higher in at least 9 of the 10 trainings with the same seed. How much it helps is the average error without it, divided by the average error with everything. There is no pass mark. This is to understand, not to pass.

**What is known already.** [An earlier study](steps.md#results) switched signals off for eight programs written with `bg.table`. With 50 runs and without the gradient the error was up to about twice as high, for example 0.010 instead of 0.005 on the shortest way. Without the gradient and without seeing which numbers were read it was 0.03 to 0.86. It had no wrong gradient, and it never switched off the options or the reads alone. While writing this script, one training each with seed 20 was seen:

| Program | Everything | No gradient | Wrong gradient | No options | No reads | Only the result |
|---|---|---|---|---|---|---|
| No neighbours | 0.0022 | 0.0035 | 0.76 | 0.0080 | 0.026 | 0.46 |
| Tax | 0.0043 | 0.0071 | 0.56 | 2.93 | 0.115 | 0.020 |

**Predictions**

1. **Only the result** has at least 10 times the error of everything on 6 of 7, not on the tax. So the structure alone is not enough.
2. **No gradient** stays at 0.02 or below on at least 6 of 7. Its error is 1.3 to 4 times as high as with everything. So the gradient helps, but most of the advantage does not come from it.
3. **Wrong gradient** is above 0.2 on all 7.
4. **No reads** raises the error more than no gradient on all 7.
5. With 10 runs the gradient lowers the error by a larger factor than with 50, on at least 5 of 7.

**Changed after the start: much longer inputs.** The owner asked for inputs far beyond what was practised, because a student can solve the practised size with a shortcut. The runs were stopped after about 35 of 560 trainings and started again from the beginning, with the same seeds. New is only that every student is also asked at 3, 5 and 10 times the size, 200 inputs each, without more training. The shortest way, matching and matrices leave out the largest sizes, because the program takes too long to compile there. What was seen before this change: the first trainings with seed 100, and one training each with seed 20 of the student that is shown everything:

| Program | Size taught | 1.5 times | 2 times | 3 times | 5 times | 10 times |
|---|---|---|---|---|---|---|
| Stock | 0.0003 | 0.0006 | 0.0007 | 0.0020 | 0.012 | 0.095 |
| Best stretch | 0.0005 | 0.0020 | 0.0067 | 0.024 | 0.099 | 0.37 |
| No neighbours | 0.0020 | 0.0056 | 0.015 | 0.16 | 3.5 | 10.4 |
| Shortest way | 0.0006 | 0.0022 | 0.0099 | 0.16 | 37 | |
| Matching | 0.0090 | 0.0072 | 0.015 | 0.11 | 9.9 | |
| Matrices | 0.0023 | 0.0057 | 0.013 | 0.48 | | |

So the student passes at 1.5 times the size, which is all that item 2 asks for, and fails far beyond it.

6. **Prediction for the longer inputs:** without the gradient the error at 3 times the size is higher than with everything, on at least 5 of 6 programs.

**Command:**

```bash
python reports/behaviorgrad/what_helps.py run out.jsonl
python reports/behaviorgrad/what_helps.py show out.jsonl
```
