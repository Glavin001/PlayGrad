# Is it better than learning from results alone?

This is the test for item 6 of the [roadmap](../roadmap.md). Two students learn the same calculation:

- **Ours:** `bg.teach(program, budget=50)`. It runs the program 50 times with random inputs and learns from every step.
- **Results alone:** `bg.teach(program, budget=50, guide="true")`. A network with two layers of 64 that sees only the inputs and the final result of each run.

## Protocol, written before the runs

**Programs.** The 14 versions of 7 calculations from [the study on ordinary Python](natural.md), at the size taught there. The programs of item 3 follow when they work.

**Trainings.** 10 each, seeds 100 to 109. For the same seed both students get the same 50 runs and are tested on the same 4,000 new inputs.

**Error.** Average distance from the right result, divided by the standard deviation of the right results. 0 is perfect, always giving the same answer gets about 0.8.

**Pass marks.** Agreed with the owner before the runs. A version meets a mark if at least 9 of its 10 trainings do.

1. **Same 50 runs.** The error of ours is at most a tenth of the other one. Where results alone reach 0.05 or better, ours only has to be no worse. All 14 versions have to meet this.
2. **100 times fewer runs.** Results alone get 5,000 runs, ours still 50. Ours has to have the smaller error. 13 of the 14 versions have to meet this. Results alone are trained twice, with 4,000 updates (the default) and with 400,000, which should take at least as long as ours. The better of the two counts in every training.

The computing time of both is reported and has no mark.

**One comparison for each calculation.** All versions of a calculation have the same inputs and exactly the same results. Results alone cannot tell them apart, so it is trained once for each calculation and seed. Ours is trained for every version.

**Ours is measured already:** these are the ten trainings of [the study on ordinary Python](natural.md#results).

**What was seen before the marks were set.** Ours as measured there, and one training of results alone for each calculation with seed 20, which is not used here:

| Calculation | Ours, 50 runs, weakest version | Results alone, 50 runs | 5,000 runs, 4,000 updates | 5,000 runs, 200,000 updates |
|---|---|---|---|---|
| Shortest way | 0.0019 | 0.967 | 0.211 | 0.283 |
| Matching | 0.0069 | 0.837 | 0.189 | 0.221 |
| Best stretch | 0.0023 | 0.408 | 0.072 | 0.076 |
| No neighbours | 0.0026 | 0.394 | 0.048 | 0.016 |
| Stock | 0.0004 | 0.369 | 0.038 | 0.013 |
| Matrices | 0.0032 | 0.254 | 0.028 | 0.008 |
| Tax | 0.0039 | 0.021 | 0.006 | 0.0003 |

So the tax is expected to miss the second mark. That is why 13 of 14 are asked for and why the first mark has an exception.

**What this test cannot show**

- **Our student is told more.** It gets the list of steps, how many options each one has, and the fixed numbers in their formulas. Results alone get none of this. [An earlier study](steps.md#results) separates the two: a student that is told the same steps but sees only the final result had errors of 0.49 to 1.33 with 50 runs on seven programs. With everything shown it had 0.001 to 0.005.
- **We chose these programs ourselves.** Programs that nobody here wrote are item 7.

**Command:**

```bash
python reports/behaviorgrad/natural.py run ours.jsonl
python reports/behaviorgrad/alone.py run alone.jsonl
python reports/behaviorgrad/alone.py show ours.jsonl alone.jsonl
```
