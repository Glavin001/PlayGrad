# Practised on short inputs, asked about much longer ones

This is the test for item 2b of the [roadmap](../roadmap.md). A student that solved the practised size with a shortcut fails on longer inputs. So we practise with short ones and ask about inputs up to 20 times as long.

## What was wrong

`bg.teach` taught small networks to look, calculate and choose. A network is only right close to what it was taught with. [Two things broke](what-helps.md#protocol-written-before-the-runs) on longer inputs:

- **The place was learned only approximately.** After 5-digit additions the student read "digit 30" from the wrong place.
- **The numbers got larger than any in the lessons.** A sum over 40 days is larger than one over 8, and the network had to guess.

## What `bg.teach` does now

For each part of the student it first looks for the simplest rule that gets **every** lesson right ([`simple.py`](../../behaviorgrad/simple.py)). Only where there is none does a network learn it, as before.

| Part | Simple rule | Found from |
|---|---|---|
| Which number to read | A formula of step and option with whole or half numbers, such as "row i - 1, column j" | The places that were read |
| What an option gives | A straight line: number read times its slope, added up | **The gradient** |
| Which option counts | The smallest, the largest, or the one closest to 0 | Options and results |

**What the gradient does here.** It is taken for every number that a step reads. If it is the same in all lessons, or equal to a fixed number in the formula such as the length of a road, then this part is a straight line. A straight line holds for every number, however large. An example from the cheapest order of matrices:

```
c = cost[i, k] + cost[k + 1, j] + size[i] * size[k + 1] * size[j + 1]
```

The gradient for both costs is always 1. So they are added, exactly. The gradient for the three sizes changes from lesson to lesson. So their product goes to a network, and only that. The costs grow with the number of matrices, the sizes do not. The network is not told row and column either, because the lessons show that they change nothing. Without the gradient the line is not straight as a whole, and all of it goes to the network.

**This changes what "student" means.** In 12 of the 13 versions, and in addition, nothing is left for a network. The student then consists of rules that were found in the lessons, and there is no training. It is still told the list of steps, how many options each has, and the fixed numbers in their formulas.

## Protocol, written before the runs

**Addition.** Practised with 50 random additions of 5-digit numbers. Asked about 200 new problems each with 5, 10, 20, 30, 40, 50 and 100 digits. Half of them have long chains of carries. A problem is right only if every digit is right. The right digits come from Python's own numbers.

**Calculations.** The 13 versions of [item 2](natural.md), practised with 50 runs at the usual size, asked about 200 new inputs at 5 and at 10 times the size. Error: average distance from the right result, divided by the standard deviation of the right results.

**Trainings.** 10 each, seeds 100 to 109. Nobody practises on longer inputs.

**Pass marks,** agreed with the owner before building. At least 9 of 10 trainings have to meet them:

1. Addition: at least 99% of the problems right at every length from 10 to 100 digits.
2. Every one of the 13 versions: an error of at most 0.05 at 5 and at 10 times the size.

**Compared with, no pass mark:**

- **Without the gradient.** The same search for rules. The only way to find a straight line is then to fit all numbers of a line at once.
- **Networks only,** on addition: what `bg.teach` did before.
- **Digit by digit,** on addition: a recurrent network (GRU, 64 numbers wide, 4,000 updates) that reads both numbers from the last digit to the first and is taught with the right sums only. It can be asked about any length. Once with the same 50 runs, once with 5,000.

**What was looked at while building:** seeds 20 to 23, 20 digits, and 5 times the size. Never more than that with the new code. What came out:

| | With the gradient | Without |
|---|---|---|
| Addition, 20 digits (2 trainings) | 100% | 100% |
| 12 versions without matrices, 5 times the size (1 or 2 trainings each) | 0.0000 | 0.0000 |
| Matrices, 5 times the size (4 trainings, without the gradient 3) | 0.003 to 0.008 | 0.36 to 0.47 |
| Digit by digit, 20 digits | 0% with 50 runs, 99% with 5,000 | |

The first version of the code had 0.010 to 0.082 on matrices with the gradient, with the same four seeds. The network for the product also got row and column, which are larger in larger tables. Leaving them out was the only change made after looking at 5 times the size.

**Predictions**

1. Addition: 100% at every length in all ten trainings, with and without the gradient.
2. The 12 versions without matrices: at most 0.0001 at 10 times the size, with and without the gradient.
3. Matrices with the gradient: at most 0.05 at 10 times the size in at least 9 of 10. Without it above 0.2 in all ten. This is the only one of the 13 where the gradient makes the difference.
4. Networks only: at least 99% at 10 digits in most trainings, 0% at 50 and more.
5. Digit by digit: 0% from 10 digits on with 50 runs. With 5,000 runs above 90% at 20 digits, and less at 100.

**Command:**

```bash
python reports/behaviorgrad/longer.py run out.jsonl
python reports/behaviorgrad/longer.py show out.jsonl
```

## Results

**Both pass marks are met.** 310 trainings at commit 8bf0ed9, none left out, asked once.

**Addition, practised on 5 digits.** Share of new problems with every digit right, average of ten trainings, lowest and highest in brackets:

| Digits | `bg.teach` | Without the gradient | Networks only | Digit by digit, 50 runs | Digit by digit, 5,000 runs |
|---:|---:|---:|---:|---:|---:|
| 5 | 100% | 100% | 100% | 4% (1 to 11) | 99.9% (99.5 to 100) |
| 10 | **100%** | 100% | 100% | 0% | 99.6% (99 to 100) |
| 20 | **100%** | 100% | 100% | 0% | 97% (93 to 99) |
| 30 | **100%** | 100% | 100% | 0% | 96% (90 to 99.5) |
| 40 | **100%** | 100% | 6% (0 to 11) | 0% | 93% (82 to 98) |
| 50 | **100%** | 100% | 0.5% (0 to 1.5) | 0% | 92% (83 to 97) |
| 100 | **100%** | 100% | 0% | 0% | 83% (58 to 96) |

All 14,000 answers of `bg.teach` are right in every digit. Mark 1 is met in 10 of 10 trainings.

**Calculations.** Error, average of ten trainings, lowest and highest in brackets:

| | Size taught | 5 times | 10 times |
|---|---:|---:|---:|
| 12 versions without matrices, with and without the gradient | below 0.00001 | below 0.00001 | below 0.00001 |
| Matrices, with the gradient | 0.0013 (0.0008 to 0.0018) | **0.0039** (0.0019 to 0.0056) | **0.0065** (0.0028 to 0.0126) |
| Matrices, without the gradient | 0.0080 (0.0063 to 0.0103) | 0.30 (0.21 to 0.43) | 1.33 (0.67 to 2.09) |

Mark 2 is met by 13 of 13 versions, each in 10 of 10 trainings.

**What does the gradient do for longer inputs?**

- **In 1 of 13 versions it decides.** On the matrices the error at 10 times the size is 0.0065 with the gradient and 1.33 without. 1.33 is worse than always giving the same answer. At the size taught both pass, so a test there would not have shown it.
- **In the other 12 and in addition it makes no difference with 50 runs.** Their lines are straight as a whole. Then the numbers alone are enough to find the line.
- **The rule for when it matters:** a line that adds something straight to something that is not, such as `cost + cost + size * size * size`. The gradient takes them apart. We have one such version among the 13.
- **With very few runs it matters too.** After a single addition of 3-digit numbers, `bg.teach` is right on all 20-digit problems tested, and without the gradient a part is left to a network. This is one test in [the test suite](../../tests/test_bg_simple.py), not a study with ten trainings.

**Predictions:** 1, 2 and 3 were right. 4 was right except that networks only still get 0.5% at 50 digits, not 0%. 5 was right.

**Networks only did better than in the trial.** There they got 4% to 16% at 30 digits, here 100%. The trial used another version of the addition program and other lessons, so the two cannot be compared directly.

**What this does not show**

- **It is mostly not a network that generalizes.** In 12 of 13 versions and in addition the student is a set of rules found in the lessons. Straight lines and whole-number formulas for places are kinds of rules that we chose to look for. They fit these programs well.
- **The student is told the list of steps,** also for the longer input: how often the loop runs and how many options each step has. The network that reads digit by digit is not told this. It is only given the digits from the last to the first, which suits addition.
- **The programs were known** while this was built. Programs that nobody here wrote are item 7.

## Limits known before the runs

- **One size can be misleading.** If a program reads `x[n - 1 - i]` and is practised with n = 5 only, then "4 - i" gets every lesson right too. The student stops with a message if this leads to a place that is not there. It cannot notice a place that is there but wrong.
- **A lesson has to contain the case.** From one single addition without a carry nobody can learn to carry.
- **A network stays a network.** Where the numbers inside a product grow with the size, the student is still wrong far outside.
- **Right for all lessons is not a proof.** [The trial from 29 December](language-models.md) also checked every case that can occur and could multiply numbers with 20 digits. This is not part of `bg.teach`.
