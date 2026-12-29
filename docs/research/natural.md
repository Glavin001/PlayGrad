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

**Command:**

```bash
python reports/behaviorgrad/natural.py run natural.jsonl && python reports/behaviorgrad/natural.py show natural.jsonl
```
