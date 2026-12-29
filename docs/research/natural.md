# Does it matter how the author writes a program?

This is the test for items 1 and 2 of the [roadmap](../roadmap.md). The same calculation can be written with `if` or `min`, with a list or two names, with a loop or a function that calls itself. A student should learn every version equally well.

## Protocol, written before the runs

**Programs.** 14 versions of 7 calculations in ordinary Python, in [`programs/natural.py`](../../behaviorgrad/programs/natural.py). None uses `bg.table`.

| Program | Versions | Taught with | Larger, never taught |
|---|---|---|---|
| Stock | `if`; `min`; a list, then `min`; backwards with `max` | 6 days | 9 days |
| Best stretch | `max`; two `if` | 8 numbers | 12 |
| No neighbours | two names that swap; a list | 8 numbers | 12 |
| Shortest way | a list and `min`; a list and `if`; a function that calls itself | 6 places | 9 |
| Income tax | a loop over the brackets with `if` | | no size |
| Matching | two lists, one replaces the other | rows of 4 | rows of 6 |
| Matrices | a dict and `if` | 4 matrices | 6 |

**Training.** `bg.teach(program, budget=50)` and nothing else: 50 runs with random inputs and default settings. 10 trainings each, seeds 100 to 109.

**Error.** Average distance from the right result, divided by the standard deviation of the right results. On 4,000 new inputs at the size taught, on 1,000 at the larger size. 0 is perfect, a constant answer gets about 0.8.

**Pass marks**, from the roadmap:

- Item 1: an error of at most 0.02 in at least 9 of 10 trainings, for all 14 versions.
- Item 2: an error of at most 0.05 on larger inputs in at least 9 of 10 trainings, for the 13 versions that have a size. A version that is taught in a way that can't take larger inputs misses it.
- **Existing programs must not get worse.** `best_stretch`, `no_neighbours`, `project`, `matrix_chain`, `align`, `shortest`, `income_tax`, `route`, `trip` and `product` are measured the same way, before and after. `reserve` is measured too, but it doesn't work today.

**What was seen before.** The way of following names was tried out on these 14 versions with seeds 20 to 22. Seeds 100 to 109 were not used for that. In the trial all versions met item 1. The shortest way with `if` missed item 2 in 2 of 3 trainings (0.040, 0.056, 0.060).

**Added before the runs, after the first commit of this protocol.**

- *Why the shortest way with `if` missed item 2.* On 9 places there are roads over 6, 7 and 8 places. The longest road in training goes over 5. The student had to guess the factor `(j - i) ** .8` for them. Seed 20: with the right way put in for these roads only, the error went from 0.060 to 0.010. For the version with `min`, seed 21, from 0.029 to 0.008.
- *What was changed.* The student is now told the fixed numbers in the formula of every option, here `(j - i) ** .8`, and can add up products of a number it read and a fixed number. That they have to be multiplied, and with which number, it has to learn. **This makes the test on larger inputs easier than before:** the student no longer has to find out `(j - i) ** .8` for longer roads. It only changes lines whose fixed numbers differ between options or steps. Among the 14 versions these are the shortest way and the tax.
- *What was tried before this,* on seeds 20 to 22 only: nine other variants, two of them stopped after one seed. In each of them at least one training of `matrices` or of the shortest way had an error above 0.05 on larger inputs. The best one that does **not** tell the fixed numbers used products of any two numbers read. It brought the shortest way to 0.025 to 0.044, but `matrices` to 0.113.
- *After the change,* seeds 20 to 22: the shortest way with `if` 0.0020 to 0.0048 on larger inputs, `matrices` as before, up to 0.047.

**Command:**

```bash
python reports/behaviorgrad/natural.py run natural.jsonl && python reports/behaviorgrad/natural.py show natural.jsonl
```

## How ordinary Python is followed

The shortest way with `if`:

```python
first = [0] + [99] * (n - 1)
for j in range(1, n):
    for i in range(j):
        way = first[i] + slow[i, j] * (j - i) ** .8
        if way < first[j]:
            first[j] = way
return first[n - 1]
```

1. **Places.** Every name, list element and dict entry that ever holds something calculated from the inputs gets one place in memory. Here these are `way` and `first[0]` to `first[5]`. A new number overwrites the old one, as in Python.
2. **`if` becomes a step.** Both sides run, one after the other from the same start. Every place that then differs becomes one step with two options: `first[j]` is either `way` or stays as it is. The numbers in memory decide which option counts.
3. **Where a step is.** Each step knows the whole numbers its line works with, here `j` and `i`. From them the student learns which places it has to read.
4. **What does not fit is left alone.** If one side ends the loop, or makes a list longer than the other side does, the `if` stays two ways through the code.

This happens on a copy of the author's code. The author's own function stays the truth: both are compared on random inputs, and any difference is an error. The code is in [`names.py`](../../behaviorgrad/names.py). [`test_bg_natural.py`](../../tests/test_bg_natural.py) compares 50 small programs with plain Python.

**An error found after the first commit of this code.** Random programs showed it: if one side of an `if` replaced a list (`row = new`) and the other side changed the old one (`row[2] = b`), the steps used the old list without the change. It is fixed and has a test. None of the measured programs does this.
