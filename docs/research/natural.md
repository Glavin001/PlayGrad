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

## Results

**Both pass marks are met.** 25 programs, 10 trainings each, seeds 100 to 109, none left out and none stopped.

- **Item 1:** all 14 versions have an error of at most 0.02 in 10 of 10 trainings. The highest single value is 0.0101 (`matching`).
- **Item 2:** all 13 versions with a size have an error of at most 0.05 on larger inputs in 10 of 10 trainings. The highest single value is 0.0337 (`matrices`).
- **Existing programs:** the ten that worked before still meet both marks.

*Before* is the library at commit 2b56fc8 (`main`), *now* is commit e409690. The code changed after that: the error with lists described above, a table that is filled from the inputs in one line, and two messages. For all programs that are taught step by step, except `income_tax`, the final code gives the student exactly the same steps and numbers as the measured one. `product` has no steps. One of its trainings, and one each of `shortest, if`, `matrices` and `matrix_chain`, were repeated with the final code and gave the same errors to the last digit. Every cell has the average, the highest of the ten trainings in brackets, and how many meet the mark. *Stops* means that `bg.teach` ended with "more than 512 ways through this code". *None* means that there is no student that could take larger inputs.

| The 14 versions | Error before | **Error now**, at most 0.02 | Larger inputs before | **Larger inputs now**, at most 0.05 |
|---|---|---|---|---|
| stock, if | 0.3297 (0.3774), 0 of 10 | 0.0004 (0.0006), 10 of 10 | none | 0.0007 (0.0014), 10 of 10 |
| stock, min | 0.3297 (0.3774), 0 of 10 | 0.0003 (0.0005), 10 of 10 | none | 0.0006 (0.0013), 10 of 10 |
| stock, list | 0.3297 (0.3774), 0 of 10 | 0.0002 (0.0003), 10 of 10 | none | 0.0004 (0.0007), 10 of 10 |
| stock, backwards | 0.3297 (0.3774), 0 of 10 | 0.0003 (0.0004), 10 of 10 | none | 0.0006 (0.0011), 10 of 10 |
| stretch, max | stops | 0.0023 (0.0035), 10 of 10 | none | 0.0027 (0.0037), 10 of 10 |
| stretch, if | stops | 0.0008 (0.0016), 10 of 10 | none | 0.0022 (0.0056), 10 of 10 |
| neighbours, two names | 0.2045 (0.2208), 0 of 10 | 0.0026 (0.0041), 10 of 10 | none | 0.0066 (0.0121), 10 of 10 |
| neighbours, list | 0.2045 (0.2208), 0 of 10 | 0.0018 (0.0027), 10 of 10 | none | 0.0044 (0.0067), 10 of 10 |
| shortest, min | stops | 0.0019 (0.0033), 10 of 10 | none | 0.0045 (0.0091), 10 of 10 |
| shortest, if | stops | 0.0008 (0.0013), 10 of 10 | none | 0.0025 (0.0040), 10 of 10 |
| shortest, function | stops | 0.0019 (0.0033), 10 of 10 | none | 0.0045 (0.0091), 10 of 10 |
| tax | 0.0018 (0.0057), 10 of 10 | 0.0039 (0.0074), 10 of 10 | no size | no size |
| matching | stops | 0.0069 (0.0101), 10 of 10 | none | 0.0074 (0.0086), 10 of 10 |
| matrices | stops | 0.0032 (0.0083), 10 of 10 | none | 0.0195 (0.0337), 10 of 10 |

The shortest way with `min` and the one with a function have the same numbers, because the student gets the same steps from both.

| Existing programs | Error before | **Error now**, at most 0.02 | Larger inputs before | **Larger inputs now**, at most 0.05 |
|---|---|---|---|---|
| best_stretch | 0.0020 (0.0032), 10 of 10 | 0.0020 (0.0032), 10 of 10 | 0.0024 (0.0031), 10 of 10 | 0.0024 (0.0031), 10 of 10 |
| no_neighbours | 0.0023 (0.0044), 10 of 10 | 0.0023 (0.0044), 10 of 10 | 0.0064 (0.0103), 10 of 10 | 0.0066 (0.0104), 10 of 10 |
| project | 0.0012 (0.0025), 10 of 10 | 0.0012 (0.0025), 10 of 10 | 0.0194 (0.0540), 9 of 10 | 0.0191 (0.0534), 9 of 10 |
| matrix_chain | 0.0030 (0.0036), 10 of 10 | 0.0031 (0.0037), 10 of 10 | 0.0063 (0.0073), 10 of 10 | 0.0064 (0.0076), 10 of 10 |
| align | 0.0043 (0.0056), 10 of 10 | 0.0044 (0.0061), 10 of 10 | 0.0050 (0.0057), 10 of 10 | 0.0049 (0.0058), 10 of 10 |
| shortest | 0.0058 (0.0075), 10 of 10 | 0.0026 (0.0035), 10 of 10 | 0.0258 (0.0525), 9 of 10 | 0.0059 (0.0079), 10 of 10 |
| income_tax | 0.0006 (0.0011), 10 of 10 | 0.0007 (0.0010), 10 of 10 | no size | no size |
| route | 0.0000 (0.0002), 10 of 10 | 0.0041 (0.0083), 10 of 10 | no size | no size |
| trip | 0.0020 (0.0043), 10 of 10 | 0.0020 (0.0043), 10 of 10 | no size | no size |
| product | 0.0020 (0.0028), 10 of 10 | 0.0020 (0.0028), 10 of 10 | no size | no size |
| reserve | 0.2021 (0.2468), 0 of 10 | 0.0004 (0.0007), 10 of 10 | no size | no size |

**Measured again.** After these runs the framework learned to follow functions beside the rule, see the next section. This changed what the student gets for one of the 25 programs, `income_tax`, because it has several `return`s. Its ten trainings were repeated at commit 811133e: 0.0007, at most 0.0010, 10 of 10. The table has the first measurement, with the same average.

**Measured again with simple rules, commit 8bf0ed9.** Since [item 2b](longer-inputs.md) `bg.teach` looks for simple rules before it trains networks. All 25 programs, same seeds, 10 trainings each: all of them meet both marks in 10 of 10, and none got worse. In 22 programs nothing is left for a network, and all errors are below 0.000001. The other three, mean and largest:

| | Error on new inputs, at most 0.02 | Larger inputs, at most 0.05 |
|---|---|---|
| matrices | 0.0013 (0.0016) | 0.0015 (0.0019) |
| matrix_chain | 0.0013 (0.0016) | 0.0020 (0.0030) |
| product, as before with results and gradient | 0.0020 (0.0028) | no size |

**What got worse** (at the first measurement)

- `route`: from 0.0000 to 0.0041, at most 0.0083. Fixed numbers in its list now have a place in memory, so the student has more steps to learn than before.
- `tax`: from 0.0018 to 0.0039, at most 0.0074.
- `project` misses the mark on larger inputs in 1 of 10 trainings, seed 109, with 0.0534. Before, the same seed missed it with 0.0540.

**What this does not show**

- The student was told the fixed numbers on the shortest way, see "Added before the runs". Without them, larger inputs were not reliably below 0.05 in the trial.
- "Larger" is 1.5 times the size taught, not more.
- Programs that keep several ways can get slow. For a random program with 27 ways and 1,491 steps, the steps and their slopes were not compiled after 80 seconds, so their results are unchecked. `bg.report` does not warn about this yet.
- These 14 versions were known while the following of names was built. Whether it works for programs that nobody here wrote is item 7 of the roadmap.
- How much better this is than learning from results alone: [results-alone.md](results-alone.md).

## Functions beside the rule, added after the measurement

None of the 14 versions calls a function that stands outside of the rule. Random programs led to this gap: `clip(x)` with one `if`, written beside the rule and called for four numbers, became 16 ways through the code and could not be learned. Three things were changed:

1. **Such functions are followed as well,** wherever they stand, except those of libraries. The numbers they are called with get a place in memory, like any other name.
2. **`if a: return 1` followed by more code** becomes one step. Inside a loop it still makes several ways.
3. **Several calls with the same whole numbers,** as in `clip(x) + clip(y)`, count as if the code stood at the line of the call. Otherwise the student would get the same question twice with two different right answers.

One training each with 50 runs, seed 20. This is a trial and not part of the measurement above:

| Program | Error | On 9 instead of 6 |
|---|---|---|
| Shortest way with `better(new, old)` | 0.002 | 0.006 |
| Sum of `clip(a - b)` over neighbours | 0.0004 | 0.0007 |
| Postage for parcels, `fee(kg)` with three `return`s | 0.0004 | 0.005 |

Before the numbers of a call got places of their own, the first program could not be taught in steps and ended at 0.96.
