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

## Results

**Both pass marks are met.** 210 trainings of results alone at commit d081a2d and the 140 trainings of ours, none left out.

- **Mark 1, same 50 runs: 14 of 14 versions,** each in 10 of 10 trainings. On average the error of results alone is 90 to 1,500 times as large as ours, except on the tax, where it is 5 times as large.
- **Mark 2, 100 times fewer runs: 13 of 14 versions.** The tax misses it in all 10 trainings, as expected.

Every cell has the average and, in brackets, the lowest and highest of the ten trainings. For 5,000 runs it is the better of the short and the long training.

| Version | Ours, 50 runs | Results alone, 50 runs | Mark 1 | Results alone, 5,000 runs | Mark 2 |
|---|---|---|---|---|---|
| stock, if | 0.0004 (0.0003 to 0.0006) | 0.3297 (0.2640 to 0.3774) | 10 of 10 | 0.0174 (0.0159 to 0.0193) | 10 of 10 |
| stock, min | 0.0003 (0.0001 to 0.0005) | 0.3297 (0.2640 to 0.3774) | 10 of 10 | 0.0174 (0.0159 to 0.0193) | 10 of 10 |
| stock, list | 0.0002 (0.0002 to 0.0003) | 0.3297 (0.2640 to 0.3774) | 10 of 10 | 0.0174 (0.0159 to 0.0193) | 10 of 10 |
| stock, backwards | 0.0003 (0.0002 to 0.0004) | 0.3297 (0.2640 to 0.3774) | 10 of 10 | 0.0174 (0.0159 to 0.0193) | 10 of 10 |
| stretch, max | 0.0023 (0.0015 to 0.0035) | 0.4599 (0.3967 to 0.5158) | 10 of 10 | 0.0752 (0.0720 to 0.0810) | 10 of 10 |
| stretch, if | 0.0008 (0.0003 to 0.0016) | 0.4599 (0.3967 to 0.5158) | 10 of 10 | 0.0752 (0.0720 to 0.0810) | 10 of 10 |
| neighbours, two names | 0.0026 (0.0008 to 0.0041) | 0.4161 (0.3301 to 0.4745) | 10 of 10 | 0.0201 (0.0169 to 0.0224) | 10 of 10 |
| neighbours, list | 0.0018 (0.0010 to 0.0027) | 0.4161 (0.3301 to 0.4745) | 10 of 10 | 0.0201 (0.0169 to 0.0224) | 10 of 10 |
| shortest, min | 0.0019 (0.0013 to 0.0033) | 0.7635 (0.6925 to 0.8261) | 10 of 10 | 0.1965 (0.1876 to 0.2026) | 10 of 10 |
| shortest, if | 0.0008 (0.0005 to 0.0013) | 0.7635 (0.6925 to 0.8261) | 10 of 10 | 0.1965 (0.1876 to 0.2026) | 10 of 10 |
| shortest, function | 0.0019 (0.0013 to 0.0033) | 0.7635 (0.6925 to 0.8261) | 10 of 10 | 0.1965 (0.1876 to 0.2026) | 10 of 10 |
| tax | 0.0039 (0.0020 to 0.0074) | 0.0185 (0.0099 to 0.0383) | 10 of 10 | 0.0003 (0.0002 to 0.0004) | 0 of 10 **misses** |
| matching | 0.0069 (0.0038 to 0.0101) | 0.9190 (0.8168 to 1.0509) | 10 of 10 | 0.1836 (0.1758 to 0.1907) | 10 of 10 |
| matrices | 0.0032 (0.0019 to 0.0083) | 0.2920 (0.2101 to 0.3581) | 10 of 10 | 0.0076 (0.0067 to 0.0082) | 9 of 10 |

**Where it was close or went the other way**

- **Matrices** meets the second mark with 9 of 10. In training 103 ours had 0.0083 and results alone 0.0081.
- **The tax** is learned better from results alone when there are 5,000 runs: 0.0003 against 0.0039. It has only two inputs and is made of a few straight lines. It also needed the exception in the first mark: in every training ours was better, by 1.7 to 9.3 times, but never ten times.

**With the student since item 2b.** `bg.teach` now looks for [simple rules](longer-inputs.md) first. The table above is from before. With the new student (commit 8bf0ed9, same seeds and runs) the tax has an error below 0.000001 and matrices at most 0.0016, both below the best training of results alone with 5,000 runs (0.0002 and 0.0067). So all 14 versions meet the second mark now, each in 10 of 10 trainings. Results alone were not trained again.

**Computing time**

| Seconds for one training | Ours | Results alone, 50 runs | 5,000 runs, short | 5,000 runs, long |
|---|---|---|---|---|
| stock, if | 39 | 3 | 3 | 111 |
| stock, min | 30 | 3 | 3 | 111 |
| stock, list | 29 | 3 | 3 | 111 |
| stock, backwards | 23 | 3 | 3 | 111 |
| stretch, max | 38 | 3 | 3 | 112 |
| stretch, if | 54 | 3 | 3 | 112 |
| neighbours, two names | 37 | 2 | 2 | 112 |
| neighbours, list | 22 | 2 | 2 | 112 |
| shortest, min | 22 | 3 | 3 | 129 |
| shortest, if | 58 | 3 | 3 | 129 |
| shortest, function | 25 | 3 | 3 | 129 |
| tax | 28 | 2 | 2 | 108 |
| matching | 95 | 2 | 3 | 111 |
| matrices | 61 | 2 | 2 | 108 |

- **With default settings results alone are done much sooner,** in 2 to 3 seconds against 22 to 95. What is saved is runs of the program, not computing time.
- **More computing time did not close the gap.** The long training of results alone took longer than ours on average for every version. In one single training, on matrices, ours took 2 seconds longer. It helped on stock, no neighbours, matrices and the tax. On best stretch, the shortest way and matching the short training was better.

**What this does not show**

- It holds for these 14 versions. The programs of item 3 do not work yet, and programs that nobody here wrote are item 7.
- Our student is told the list of steps, see the protocol.
- Results alone had one kind of network, two layers of 64. Larger ones were not tried.
