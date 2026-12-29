# Does every game reach 95%?

For item 4 of milestone 1 in the [roadmap](../roadmap.md): every game in `behaviorgrad/programs/` wins at least 95% at the practised size. This is a measurement. Nothing in `behaviorgrad/` was changed for it.

## Protocol

Written and committed before the runs that count.

**Pass mark, from the roadmap.** A training passes if its student wins at least 95% of its games. A game passes if at least 9 of 10 trainings pass, with the default settings of `bg.teach`.

**Runs.** Seeds 1000 to 1009, each as `bg.teach(game, seed=seed)` with nothing else set. Each training gets one processor core and at most 30 minutes. One that takes longer or stops with an error counts as not passed, and is shown.

**How the share of games won is measured.** After the training, the student plays 1,000 new games in the plain Python program, always with its favourite move. This is stricter than the number `bg.teach` prints, which comes from 64 games that it also uses to decide when to stop. Both are shown. Where a game has only one start and no chance, all games are the same, so one is played, and the training wins 100% or 0%. A game that sets no limit itself is lost after 100 moves.

**Games.** All `bg.Game` and `bg.Machine` classes in the folder that can be won. `Workshop`, `Yard`, `Cart`, `Ditch` and `Sledge` are only the worlds of the machines below.

| Game | Practised size | Starts | A game is won when | What the author adds beyond the goal |
|---|---|---|---|---|
| `MakeTool` | 2 trees, 6 moves | one | the tool is built | 2 stages |
| `Deliver` | 3 places, 2 parts. A bolt gets lost on 10% of the trips | one, with chance | the frame is at the gate | 3 stages |
| `Doors` | 2 doors, a note of 3 moves | 2 | the right door is opened first | |
| `Repair` | 4 faults, 2 tests | 4 | the right part is replaced first | |
| `Cross` | a ditch from 1 to 1.5, at most 60 moves | x from 0 to 0.3 | the runner lands behind the ditch | |
| `Adder` | 2 columns | all sums of two numbers up to 99 | every digit is right | |
| `JustGo` | at most 40 moves | one | the cart breaks through the door | |
| `RunUp` | the same | one | the same, after backing away to x = -0.95 | 2 stages, the first one gives the detour away |
| `Sort4`, `Sort5`, `Sort6` | 4, 5 and 6 places, at most 16, 25 and 36 steps | one | every input ends up sorted | a coach, bubble sort. By default it is not used where the game can be solved |
| `Book` | recipe books of 2 to 4 things, 1 to 3 wanted, as `Book` draws them | random | enough of the last thing is made | |
| `Through` | at most 50 moves | y from -0.6 to 0.6, x from -0.4 to -0.2 | the sledge breaks through the gate | |
| `Clumsy` | the same | the same | the same | a coach, a way that works and is slow |

A **hint** is a coach or a stage that shows a way to win. The results say which teacher was really used.

**One extra row that does not count.** `Clumsy` is `Through` with a hint. `bg.teach` gives it 1,000,000 simulated moves by default, `Through` 1,000,000,000. In a trial with seed 0, the first round with the coach already took 3,755,857, so the training stopped after 20 updates and won nothing. To say what the hint is worth, `Clumsy` is also trained with `budget=60_000_000`, as in [the earlier study](behaviorgrad.md#part-3-how-firmly-should-a-student-be-held-to-the-known-method). That is not a default setting, so it cannot make the item pass.

**Known before the runs,** from trials with seed 0, which is not used again: `Sort6` won after 248 seconds, `Through` 99.6%, `Book` 99.1%, and `Clumsy` 0%, or 100% with a budget of a billion (judged by `bg.teach` itself). `Clumsy` is expected to fail.

**Command**

```
JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/games.py --study runs/games.jsonl
JAX_PLATFORMS=cpu PYTHONPATH=. python reports/behaviorgrad/games.py --table runs/games.jsonl
```

Set up as in `.github/workflows/behaviorgrad.yml`: Python 3.12 and `locks/behaviorgrad-linux-x86_64.txt`.
