# BehaviorGrad: overview for a machine learning researcher

**The idea.** You write a task as an ordinary Python program. While the program runs, the framework records every intermediate step: all options, which values each option read, the result, and the derivative of each formula. A small model learns from this record instead of from final results only. The author writes no labels, rewards or gradients.

**Where it stands, 31 December 2026.** It works well on 14 small programs that we wrote ourselves. **What makes the difference is showing the steps, above all which values each option read. The gradient helps, but less than we hoped.** The deciding test, 20 programs that we did not write, has not been run.

| Our word | Usual term |
|---|---|
| Rule | A program that calculates one number |
| Run | One training example: random inputs, and the record of the program on them |
| Step | One `min`, `max`, `if`, `//` or `%`, or a formula that is kept |
| Showing the steps | Supervision on intermediate states, called *hints* in [CLRS](https://arxiv.org/abs/2205.15659) |
| Learning from the gradient | Matching derivatives of the target, as in [Sobolev training](https://arxiv.org/abs/1706.04859). **Not** the gradient of the loss, which every network here uses anyway |
| Error | Mean absolute error on new inputs, divided by the standard deviation of the right results. 0 is perfect, a constant answer gets about 0.8 |

## One example

The cheapest order to multiply n matrices, as an author would write it ([source](../behaviorgrad/programs/natural.py)). The only things that are ours are `@bg.rule` and the range of the inputs:

```python
@bg.rule
def matrices(size: bg.Many(bg.Real(1, 5), n + 1)):
    cost = {(i, i): 0 for i in range(n)}
    for length in range(1, n):
        for i in range(n - length):
            j = i + length
            best = 9999
            for k in range(i, j):
                c = cost[i, k] + cost[k + 1, j] + size[i] * size[k + 1] * size[j + 1]
                if c < best:
                    best = c
            cost[i, j] = best
    return cost[0, n - 1]
```

Two of the 15 steps that are recorded for one input with 3 matrices. The slope for every value that was read is in brackets, `>` marks the option that counts:

```
c = 13.44   (natural.py:184 formula)
  > gives 13.44   from cost[0,1] = 8.82 (+1), cost[2,2] = 0 (+1), size[0] = 3.5 (+1.32), size[2] = 1.2 (+3.85), size[3] = 1.1 (+4.2)
best = 10.86   (natural.py:186 where)
    option 0 gives 13.44   from c = 13.44 (+1)
  > option 1 gives 10.86   from best = 10.86 (+1)
```

**The student** has three parts for each line of code:

| Part | Input | Output |
|---|---|---|
| Look | Loop counters and option number | Which places in memory to read |
| Calculate | The values read | What the option gives |
| Choose | What every option gives | Which option counts |

- **Training:** every step is trained with the right values in memory (teacher forcing).
- **Test:** the student gets only the inputs. It writes its own results into its memory and reads them from there later.
- **Rules before networks:** for each part, `bg.teach` first looks for a simple rule that fits all examples: an integer formula for the place to read, a linear formula, or min / max. Only where none fits does a network with two layers of 64 learn it. In 12 of the 13 versions that have a size nothing is left for a network, so **the result is closer to program induction than to a trained network**.
- **The student is told a lot:** the list of steps, how many options each step has, and the constants in the formulas.

## What we measured

10 trainings each, unless noted. For the results on the 14 programs, pass marks and seeds were committed before the runs.

| Question | Result | Details |
|---|---|---|
| Does it matter how the program is written? | 14 versions of 7 calculations, 50 examples each: error at most 0.0101 in every training. Before this work 1 of 14 passed | [natural](research/natural.md) |
| Better than learning from final results only? | An MLP (2 × 64) on the same 50 examples has 90 to 1,500 times the error, on the tax 5 times. With 5,000 examples it still loses on 13 of 14. It trains in 2 to 3 seconds, ours took 22 to 95 | [results alone](research/results-alone.md) |
| Much longer inputs? | Practised on 5-digit additions: all 14,000 answers right, up to 100 digits. The 13 versions with a size: error at most 0.0126 at 10 times the size | [longer inputs](research/longer-inputs.md) |
| Which signal helps? | See the next table | [what helps](research/what-helps.md) |
| Games: gradient of winning, or PPO? | Fewer simulated moves than PPO in 5 of 5 tasks, in at least 9 of 10 runs each. It needs a list of all states, or a grid for up to three continuous quantities, so this only works for small worlds | [gradient](research/gradient.md) |
| One model for many programs? | Trained on 8,192 generated games, it wins 82% of new ones, and 56% if they need a sort of move it never saw. On a wholly new family of games 13%, from an earlier study with 512 | [new moves](research/new-moves.md), [many programs](research/many-programs.md) |

**Switching off one signal at a time.** Networks only, without the search for rules, 50 examples, average error of 10 trainings:

| Program | Everything | No gradient | Wrong gradient | Without "which values were read" | Final result only, same architecture |
|---|---:|---:|---:|---:|---:|
| Stock | 0.0004 | 0.0010 | 1.03 | 0.26 | 0.16 |
| Best stretch | 0.0008 | 0.0024 | 0.82 | 0.87 | 0.30 |
| No neighbours | 0.0018 | 0.0032 | 0.81 | 0.30 | 0.53 |
| Shortest way | 0.0008 | 0.0033 | 0.85 | 0.95 | 0.80 |
| Tax | 0.0039 | 0.0095 | 0.84 | 0.12 | 0.034 |
| Matching | 0.0069 | 0.34 | 0.82 | 0.84 | 0.93 |
| Matrices | 0.0032 | 0.0093 | 0.80 | 0.71 | 0.55 |

## Does the gradient help?

- **At the size taught: yes, moderately.** Without it the error is 1.8 to 3.9 times as high on six of seven programs. On matching, 3 of 10 trainings fail without it.
- **On longer inputs: rarely.** For networks it did not help at 5 and 10 times the size. With the search for rules it decides 1 of 13 versions, the matrices: 0.0065 with it and 1.33 without. There it separates `cost + cost`, which is linear, from the product of the sizes.
- **It can hurt.** A plain MLP on the shortest way with 50 examples got worse with gradients (1.38 against 0.81). There, 22 times as many plain results, which are as many numbers, beat them at every amount tried.
- **Where only a network can learn the step: open.** Here a step is one block, a physics simulator that we cannot look into. This is built, but **not measured**. What we saw while building, two trainings each at 5 times the length:

| Block, 12 inputs | Examples needed with gradient | Without | Factor (each training) |
|---|---:|---:|---:|
| Balls on springs, with collisions | 160 | 280 | 1.8 (1.8 and 1.7) |
| Water tanks that spill over | 8 or fewer | 42 | 5.0 (8.9 and at least 1.1) |

One gradient holds 12 extra numbers, so counting would allow a factor of 13. We expect to miss the proposed mark of 10. If the factor on springs is below 3 in the real test, we stop calling the gradient the main advantage. Springs replaced a harder block, on which the gradient did not help. [Protocol, marks and predictions](research/one-block.md).

## Reasons to doubt this

1. **We wrote the programs,** and knew them while building.
2. **The student is told the structure of the program.** The comparison with final results is therefore not one of equal information. The last column of the table above separates the two: with the same structure and only the final result, the error is 0.03 to 0.93.
3. **The baselines are weak.** One MLP size, and one GRU for addition. No transformer, no graph network, and no published method for learning algorithms was run on the same tasks.
4. **Everything is small.** Networks of width 64, programs with at most 68 steps at the size taught.
5. **The kinds of rules fit our programs.** We chose to look for linear formulas, integer places and min / max.
6. **It saves examples, not computing time.** A program is cheap to run, so this matters only where a run is expensive.

**What does not work:**

- **The knapsack,** where the place to read depends on a weight. Our student has an error of 0.17. A variant with one network for all three parts gets 0.008 at the size taught, but 4.7 on larger inputs.
- **`x % y`** with many different `y`.
- **Code that cannot be followed,** such as `break` inside an `if`, if it leads to more than 512 paths. The report often does not name the line yet.

## Related work

These are the closest we know. We have not run any of them on our programs.

- **[CLRS](https://arxiv.org/abs/2205.15659):** algorithms with supervised intermediate steps. There the hints are designed for each algorithm. Here they come from running ordinary Python.
- **[Discrete neural algorithmic reasoning](https://arxiv.org/abs/2402.11628):** perfect results on much larger graphs, taught with the steps of the algorithm.
- **[Sobolev training](https://arxiv.org/abs/1706.04859):** training networks on derivatives of the target. Our experiment with simulator blocks tests how much this saves over several steps.

What may be new is the combination: ordinary Python in, and out of it all options, reads and slopes of every step without extra work by the author. We have not done a systematic search of the literature.

## Where we would like your opinion

1. Is the simulator experiment the right test of the gradient, and are its [marks](research/one-block.md#proposed-marks) fair? They are proposals, and nothing has been measured yet.
2. Which baseline would convince you? A graph network trained with hints seems the obvious one.
3. Is a list of steps that the student is given acceptable, or does it have to find the next step by itself before this is interesting?
4. Where are single runs so expensive that needing 50 instead of 5,000 matters?

## Run it

Python 3.12, CPU only. For Linux x86-64 with fixed versions:

```bash
git clone --branch claude/natural-python https://github.com/Glavin001/PlayGrad.git && cd PlayGrad
python3.12 -m venv .venv && . .venv/bin/activate
pip install --require-hashes -r locks/behaviorgrad-linux-x86_64.txt
export JAX_PLATFORMS=cpu PYTHONPATH=.
```

On other systems use `pip install -r locks/behaviorgrad.in`. We only tested Linux x86-64.

The example above, with and without the gradient, and addition with 100 digits, in about a minute:

```bash
python reports/behaviorgrad/demo.py
```

A table of a study from its saved results, without training:

```bash
python reports/behaviorgrad/what_helps.py show docs/research/data/what-helps.jsonl
```

The tests take several minutes:

```bash
python -m pytest -q tests/test_bg_*.py
```

[All raw results and their commands](research/data/README.md).

## Where to look in the code

| File | What it does |
|---|---|
| [`names.py`](../behaviorgrad/names.py) | Follows ordinary Python: names, lists, dicts, `if` |
| [`record.py`](../behaviorgrad/record.py) | Writes down every step |
| [`steps.py`](../behaviorgrad/steps.py) | The student and its loss (`teach`) |
| [`simple.py`](../behaviorgrad/simple.py) | The search for simple rules |
| [`outside.py`](../behaviorgrad/outside.py) | A simulator or library as one step |
| [`gradient.py`](../behaviorgrad/gradient.py), [`learn.py`](../behaviorgrad/learn.py) | Games: gradient of winning, and training |
| [`reports/behaviorgrad`](../reports/behaviorgrad) | One script for each study |

**To go on:** [roadmap with all pass marks and decisions](roadmap.md), [guide to the language](behaviorgrad.md).
