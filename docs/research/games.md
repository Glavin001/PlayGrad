# Does every game reach 95%?

For item 4 of milestone 1 in the [roadmap](../roadmap.md): every game in `behaviorgrad/programs/` wins at least 95% at the practised size. This is a measurement. Nothing in `behaviorgrad/` was changed for it.

**No: 13 of 14 games pass, `Clumsy` fails.** With default settings it won no game in any of 10 trainings, because its budget ends after one round. `Through` passes with 9 of 10, so it has no room for another failure. [Results](#results).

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

## Results

Measured on 2026-12-29 on 4 cores of an Intel Xeon at 2.1 GHz, four trainings at a time, with the code and protocol of commit `03356f8`. All 150 trainings ended by themselves: no error, none stopped for time. Seconds include compiling, but not the 1,000 test games.

| Game | Trainings that passed | Games won, lowest and mean | Simulated moves, median and range | Seconds | Hint | Taught by |
|---|---:|---:|---:|---:|---|---|
| `MakeTool` | 10 of 10 | 100.0%, 100.0% | 2,543 (2,084 to 2,591) | 5 (5 to 6) | stages | an exact solution |
| `Deliver` | 10 of 10 | 100.0%, 100.0% | 2,164 (1,658 to 2,347) | 6 (6 to 6) | stages | an exact solution |
| `Doors` | 10 of 10 | 100.0%, 100.0% | 24 | 4 (4 to 4) | none | the gradient (exact) |
| `Repair` | 10 of 10 | 100.0%, 100.0% | 96 | 5 (5 to 5) | none | the gradient (exact) |
| `Cross` | 10 of 10 | 100.0%, 100.0% | 210,765 (208,679 to 213,166) | 15 (14 to 20) | none | a grid |
| `Adder` | 10 of 10 | 97.9%, 99.3% | 206,686 (205,862 to 207,544) | 9 (9 to 10) | none | an exact solution |
| `JustGo` | 10 of 10 | 100.0%, 100.0% | 114,674 (112,091 to 119,717) | 7 (6 to 8) | none | a grid |
| `RunUp` | 10 of 10 | 100.0%, 100.0% | 110,180 (110,105 to 114,686) | 8 (6 to 9) | a stage. `JustGo` is the same game without it, and passes too | a grid |
| `Sort4` | 10 of 10 | 100.0%, 100.0% | 1,630 (1,586 to 1,691) | 9 (8 to 10) | coach in the program, not used | an exact solution |
| `Sort5` | 10 of 10 | 100.0%, 100.0% | 9,369 (8,306 to 10,242) | 17 (16 to 20) | coach in the program, not used | an exact solution |
| `Sort6` | 10 of 10 | 100.0%, 100.0% | 303,526 (301,488 to 307,286) | 236 (205 to 256) | coach in the program, not used | an exact solution |
| `Book` | 10 of 10 | 99.0%, 99.6% | 401,410 (342,954 to 454,532) | 27 (24 to 32) | none | exact solutions of the games it meets |
| `Through` | 9 of 10 | 94.0%, 98.4% | 1,003,711,035 (738,066,753 to 1,003,891,158) | 38 (31 to 45) | none | trying out plans |
| `Clumsy` | 0 of 10, **fails** | 0%, 0% | 3,740,402 (3,710,877 to 3,809,856) | 5 (5 to 6) | coach | the author's coach |
| *`Clumsy` with a budget of 60 million, does not count* | 10 of 10 | 100.0%, 100.0% | 60,576,015 (59,261,200 to 60,955,844) | 10 (10 to 12) | coach | the author's coach |

### What fails

**`Clumsy`, 0 of 10.** It has the coach, so `bg.teach` gives it a budget of 1,000,000 simulated moves (`behaviorgrad/learn.py`, the line `budget = budget or (…)`). The first round costs about 3.7 million, because the coach is played to the end after every option. The training stops there, after 20 updates. `bg.teach` reports the 0% correctly, but does not say that the budget was the reason. With 60 million, 10 of 10 trainings won all 1,000 games. So the game can be learned, and the default budget prevents it.

### What only just passes

**`Through`, 9 of 10.** Seed 1003 won 94.0% of 1,000 new games. The next lowest are 96.6% and 97.7%. 7 of 10 trainings, the failed one among them, went on until the budget of a billion moves was used up.

### Where a hint is needed

- **For the pass mark, in no game.** `Through` passes without one.
- **At the gate it helps a lot.** With the coach and a budget of 60 million, students won 100% in 10 of 10 trainings with about 61 million simulated moves. Without it they won 98.4% on average with about 1.0 billion. The students without a hint needed fewer moves to win, though: 25.4 on average, against 37.0.
- **The coach of the sorting games was not used.** `bg.teach` solved all three exactly.
- **The first stage of `RunUp` is not needed.** `JustGo` leaves it out and passes with about as many moves: 114,674 against 110,180.
- **Not tested:** `MakeTool` and `Deliver` without their stages.

### Other observations

- **`Sort6` finishes, but slowly:** 205 to 256 seconds. In the earlier try it was stopped after 112.
- **`bg.teach` shows slightly too much.** It said 100% in every passing training. On 1,000 new games `Adder` won 97.9% to 100%, `Book` 99.0% to 100% and `Through` 96.6% to 100%. For the failed `Through` training it said 98%, and the student won 94.0%.
- **Only one game to play:** for `MakeTool`, `JustGo`, `RunUp` and the sorting games, 100% means that this one game is won.
- **Not measured:** larger sizes than the practised ones, such as recipe books of 5 or 6 things.

### Every training

"Said" is the share of games won that `bg.teach` reports itself.

| Game | Seed | Games won | Said | Simulated moves | Seconds |
|---|---:|---:|---:|---:|---:|
| MakeTool | 1000 | 100.0% | 100% | 2,084 | 5.3 |
| MakeTool | 1001 | 100.0% | 100% | 2,506 | 5.2 |
| MakeTool | 1002 | 100.0% | 100% | 2,587 | 5.3 |
| MakeTool | 1003 | 100.0% | 100% | 2,504 | 5.3 |
| MakeTool | 1004 | 100.0% | 100% | 2,549 | 5.8 |
| MakeTool | 1005 | 100.0% | 100% | 2,556 | 5.5 |
| MakeTool | 1006 | 100.0% | 100% | 2,537 | 5.3 |
| MakeTool | 1007 | 100.0% | 100% | 2,531 | 5.4 |
| MakeTool | 1008 | 100.0% | 100% | 2,591 | 5.3 |
| MakeTool | 1009 | 100.0% | 100% | 2,558 | 5.4 |
| Deliver | 1000 | 100.0% | 100% | 2,251 | 6.1 |
| Deliver | 1001 | 100.0% | 100% | 2,214 | 6.0 |
| Deliver | 1002 | 100.0% | 100% | 2,347 | 6.2 |
| Deliver | 1003 | 100.0% | 100% | 1,658 | 6.1 |
| Deliver | 1004 | 100.0% | 100% | 2,148 | 5.9 |
| Deliver | 1005 | 100.0% | 100% | 2,145 | 5.9 |
| Deliver | 1006 | 100.0% | 100% | 2,113 | 6.0 |
| Deliver | 1007 | 100.0% | 100% | 2,288 | 6.1 |
| Deliver | 1008 | 100.0% | 100% | 2,181 | 5.9 |
| Deliver | 1009 | 100.0% | 100% | 1,662 | 6.1 |
| Doors | 1000 | 100.0% | 100% | 24 | 4.0 |
| Doors | 1001 | 100.0% | 100% | 24 | 4.3 |
| Doors | 1002 | 100.0% | 100% | 24 | 4.0 |
| Doors | 1003 | 100.0% | 100% | 24 | 4.0 |
| Doors | 1004 | 100.0% | 100% | 24 | 4.2 |
| Doors | 1005 | 100.0% | 100% | 24 | 4.3 |
| Doors | 1006 | 100.0% | 100% | 24 | 4.1 |
| Doors | 1007 | 100.0% | 100% | 24 | 4.2 |
| Doors | 1008 | 100.0% | 100% | 24 | 4.1 |
| Doors | 1009 | 100.0% | 100% | 24 | 4.2 |
| Repair | 1000 | 100.0% | 100% | 96 | 4.6 |
| Repair | 1001 | 100.0% | 100% | 96 | 4.7 |
| Repair | 1002 | 100.0% | 100% | 96 | 4.9 |
| Repair | 1003 | 100.0% | 100% | 96 | 4.7 |
| Repair | 1004 | 100.0% | 100% | 96 | 4.6 |
| Repair | 1005 | 100.0% | 100% | 96 | 4.6 |
| Repair | 1006 | 100.0% | 100% | 96 | 4.8 |
| Repair | 1007 | 100.0% | 100% | 96 | 4.6 |
| Repair | 1008 | 100.0% | 100% | 96 | 4.6 |
| Repair | 1009 | 100.0% | 100% | 96 | 4.8 |
| Cross | 1000 | 100.0% | 100% | 209,855 | 16.3 |
| Cross | 1001 | 100.0% | 100% | 210,211 | 17.1 |
| Cross | 1002 | 100.0% | 100% | 212,995 | 15.6 |
| Cross | 1003 | 100.0% | 100% | 211,757 | 20.0 |
| Cross | 1004 | 100.0% | 100% | 210,136 | 15.5 |
| Cross | 1005 | 100.0% | 100% | 209,928 | 15.4 |
| Cross | 1006 | 100.0% | 100% | 211,588 | 15.0 |
| Cross | 1007 | 100.0% | 100% | 208,679 | 14.4 |
| Cross | 1008 | 100.0% | 100% | 213,166 | 14.7 |
| Cross | 1009 | 100.0% | 100% | 211,319 | 15.3 |
| Adder | 1000 | 98.4% | 100% | 206,444 | 9.6 |
| Adder | 1001 | 100.0% | 100% | 206,660 | 9.3 |
| Adder | 1002 | 99.5% | 100% | 206,958 | 9.4 |
| Adder | 1003 | 100.0% | 100% | 207,544 | 9.3 |
| Adder | 1004 | 99.8% | 100% | 206,919 | 9.4 |
| Adder | 1005 | 99.5% | 100% | 206,712 | 9.5 |
| Adder | 1006 | 99.5% | 100% | 206,962 | 10.5 |
| Adder | 1007 | 97.9% | 100% | 205,862 | 10.2 |
| Adder | 1008 | 99.1% | 100% | 206,104 | 9.2 |
| Adder | 1009 | 99.7% | 100% | 206,313 | 9.4 |
| JustGo | 1000 | 100.0% | 100% | 114,683 | 6.6 |
| JustGo | 1001 | 100.0% | 100% | 117,042 | 6.2 |
| JustGo | 1002 | 100.0% | 100% | 117,113 | 7.3 |
| JustGo | 1003 | 100.0% | 100% | 117,133 | 7.3 |
| JustGo | 1004 | 100.0% | 100% | 112,091 | 6.5 |
| JustGo | 1005 | 100.0% | 100% | 112,151 | 7.8 |
| JustGo | 1006 | 100.0% | 100% | 119,717 | 7.3 |
| JustGo | 1007 | 100.0% | 100% | 112,091 | 6.2 |
| JustGo | 1008 | 100.0% | 100% | 112,120 | 6.1 |
| JustGo | 1009 | 100.0% | 100% | 114,666 | 7.1 |
| RunUp | 1000 | 100.0% | 100% | 110,149 | 7.1 |
| RunUp | 1001 | 100.0% | 100% | 114,686 | 8.7 |
| RunUp | 1002 | 100.0% | 100% | 110,192 | 8.1 |
| RunUp | 1003 | 100.0% | 100% | 110,105 | 7.7 |
| RunUp | 1004 | 100.0% | 100% | 110,190 | 6.5 |
| RunUp | 1005 | 100.0% | 100% | 110,162 | 7.6 |
| RunUp | 1006 | 100.0% | 100% | 110,219 | 6.6 |
| RunUp | 1007 | 100.0% | 100% | 110,171 | 8.1 |
| RunUp | 1008 | 100.0% | 100% | 112,621 | 7.4 |
| RunUp | 1009 | 100.0% | 100% | 110,161 | 6.8 |
| Sort4 | 1000 | 100.0% | 100% | 1,671 | 10.3 |
| Sort4 | 1001 | 100.0% | 100% | 1,623 | 8.3 |
| Sort4 | 1002 | 100.0% | 100% | 1,609 | 9.8 |
| Sort4 | 1003 | 100.0% | 100% | 1,632 | 8.8 |
| Sort4 | 1004 | 100.0% | 100% | 1,586 | 9.0 |
| Sort4 | 1005 | 100.0% | 100% | 1,650 | 8.4 |
| Sort4 | 1006 | 100.0% | 100% | 1,627 | 8.5 |
| Sort4 | 1007 | 100.0% | 100% | 1,691 | 8.7 |
| Sort4 | 1008 | 100.0% | 100% | 1,617 | 8.5 |
| Sort4 | 1009 | 100.0% | 100% | 1,650 | 10.2 |
| Sort5 | 1000 | 100.0% | 100% | 8,306 | 16.3 |
| Sort5 | 1001 | 100.0% | 100% | 9,304 | 16.8 |
| Sort5 | 1002 | 100.0% | 100% | 9,258 | 17.0 |
| Sort5 | 1003 | 100.0% | 100% | 9,372 | 16.4 |
| Sort5 | 1004 | 100.0% | 100% | 9,566 | 17.0 |
| Sort5 | 1005 | 100.0% | 100% | 8,409 | 16.3 |
| Sort5 | 1006 | 100.0% | 100% | 9,545 | 19.6 |
| Sort5 | 1007 | 100.0% | 100% | 9,366 | 17.6 |
| Sort5 | 1008 | 100.0% | 100% | 9,411 | 20.3 |
| Sort5 | 1009 | 100.0% | 100% | 10,242 | 18.6 |
| Sort6 | 1000 | 100.0% | 100% | 303,107 | 204.9 |
| Sort6 | 1001 | 100.0% | 100% | 304,536 | 215.3 |
| Sort6 | 1002 | 100.0% | 100% | 303,299 | 222.7 |
| Sort6 | 1003 | 100.0% | 100% | 303,504 | 212.0 |
| Sort6 | 1004 | 100.0% | 100% | 303,240 | 255.8 |
| Sort6 | 1005 | 100.0% | 100% | 307,286 | 249.9 |
| Sort6 | 1006 | 100.0% | 100% | 301,488 | 253.3 |
| Sort6 | 1007 | 100.0% | 100% | 304,485 | 224.7 |
| Sort6 | 1008 | 100.0% | 100% | 303,547 | 246.3 |
| Sort6 | 1009 | 100.0% | 100% | 304,398 | 255.4 |
| Book | 1000 | 99.0% | 100% | 342,954 | 26.7 |
| Book | 1001 | 99.6% | 100% | 424,958 | 26.7 |
| Book | 1002 | 99.7% | 100% | 383,915 | 24.7 |
| Book | 1003 | 99.8% | 100% | 421,475 | 29.9 |
| Book | 1004 | 99.5% | 100% | 454,532 | 25.9 |
| Book | 1005 | 99.6% | 100% | 437,373 | 26.0 |
| Book | 1006 | 99.7% | 100% | 395,541 | 24.3 |
| Book | 1007 | 100.0% | 100% | 361,652 | 26.6 |
| Book | 1008 | 99.8% | 100% | 407,278 | 27.7 |
| Book | 1009 | 99.2% | 100% | 358,497 | 31.8 |
| Through | 1000 | 99.6% | 100% | 1,003,869,368 | 41.0 |
| Through | 1001 | 99.8% | 100% | 1,003,569,832 | 44.7 |
| Through | 1002 | 99.5% | 100% | 1,003,644,346 | 43.3 |
| Through | 1003 | 94.0% | 98% | 1,003,891,158 | 39.0 |
| Through | 1004 | 98.5% | 100% | 1,003,812,157 | 39.7 |
| Through | 1005 | 97.7% | 100% | 900,562,569 | 36.9 |
| Through | 1006 | 100.0% | 100% | 1,003,837,678 | 37.8 |
| Through | 1007 | 96.6% | 100% | 974,157,269 | 37.9 |
| Through | 1008 | 99.9% | 100% | 1,003,777,724 | 37.8 |
| Through | 1009 | 98.3% | 100% | 738,066,753 | 30.7 |
| Clumsy | 1000 | 0.0% | 0% | 3,719,538 | 5.1 |
| Clumsy | 1001 | 0.0% | 0% | 3,721,640 | 5.3 |
| Clumsy | 1002 | 0.0% | 0% | 3,710,877 | 5.2 |
| Clumsy | 1003 | 0.0% | 0% | 3,768,067 | 5.0 |
| Clumsy | 1004 | 0.0% | 0% | 3,784,021 | 5.0 |
| Clumsy | 1005 | 0.0% | 0% | 3,713,409 | 5.2 |
| Clumsy | 1006 | 0.0% | 0% | 3,727,973 | 5.0 |
| Clumsy | 1007 | 0.0% | 0% | 3,809,856 | 5.9 |
| Clumsy | 1008 | 0.0% | 0% | 3,752,832 | 4.9 |
| Clumsy | 1009 | 0.0% | 0% | 3,797,405 | 5.2 |
| Clumsy, budget 60 million | 1000 | 100.0% | 100% | 60,648,656 | 10.0 |
| Clumsy, budget 60 million | 1001 | 100.0% | 100% | 60,141,201 | 10.5 |
| Clumsy, budget 60 million | 1002 | 100.0% | 100% | 60,586,463 | 10.3 |
| Clumsy, budget 60 million | 1003 | 100.0% | 100% | 59,261,200 | 11.1 |
| Clumsy, budget 60 million | 1004 | 100.0% | 100% | 60,565,567 | 10.1 |
| Clumsy, budget 60 million | 1005 | 100.0% | 100% | 60,323,303 | 10.2 |
| Clumsy, budget 60 million | 1006 | 100.0% | 100% | 60,595,001 | 10.0 |
| Clumsy, budget 60 million | 1007 | 100.0% | 100% | 60,955,844 | 11.6 |
| Clumsy, budget 60 million | 1008 | 100.0% | 100% | 60,826,564 | 11.0 |
| Clumsy, budget 60 million | 1009 | 100.0% | 100% | 60,045,118 | 10.0 |
