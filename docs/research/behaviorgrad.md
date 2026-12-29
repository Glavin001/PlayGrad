# Does the language teach, and does it leave the method open?

The questions, arms and rules below were written and committed before the runs. The results follow after each part.

A signal is good if it passes three tests:

1. **It is learnable.** A student that gets it does better at equal cost, on problems it has never seen.
2. **It is not prescriptive.** It accepts every correct method, also those the author did not think of.
3. **It teaches the relationships.** The student respects them on inputs it has never seen, and can use them in another order than it was taught.

## Part 1. Do derived signals teach something general?

**Task.** [Recipe books](../../behaviorgrad/programs/recipes.py). Every game has a new book of things made from one another, with just enough raw material. Making too much of anything can lose the game long before the end. Training uses books of 2 to 4 things.

**Test.** 200 unseen books of 2 to 4 things, and 200 books of 5 or 6 things. Training never uses the fifth of all books that the test draws from. The test keeps only books in which a game can be lost. A game counts as won within 1.2 times the fewest possible moves, rounded up. The student always plays its favourite move. The main measure is the mean of both panels.

**Student.** One small recurrent network for all arms. It reads the book from the last thing to the first and back with the same weights for every thing.

| Arm | Learns from |
|---|---|
| win | PPO, rewarded for the win |
| progress | PPO, plus a hand-written potential: the furthest thing in stock |
| derived reward | PPO, plus `1 - steps to win / most steps` from solving each book |
| copy | One perfect game per book |
| copy, solving free | The same, but only the moves of the perfect games are paid for |
| any win in time | States the student gets into, every move that still wins in time. The least prescriptive signal: it only rejects moves that make the test fail |
| best only | The same states, all best moves |
| all | The same states: best moves, cost of every mistake, what is allowed, steps to win |
| all but one | Each of the four left out in turn |

**Cost.** One simulated move is one unit, and the moves needed to solve a book count. Copying and judging stop after the round in which they pass 10,000, in practice at about 15,000. The PPO arms get 300,000, about twenty times more, and their score along the way is recorded, so both equal cost and long training can be compared.

**Tuning.** On seeds 100 to 103 (PPO: 100 and 101) at the full budget. Copying and judging tried learning rates .003 and .01, PPO .0003, .001 and .003. Every arm uses its own best rate.

**Runs.** Seeds 0 to 47 for copying and judging. The plan said five, but tuning runs of one arm differ by up to 35 points between seeds. Seeds 0 to 4 for PPO.

**Decision rule.** A signal stays in the default only if leaving it out costs at least 5 points, with a paired 95% interval above zero. If several fail, the one that costs least is removed first and the rest are tested again without it. This repeats until every signal left passes, or only one is left.

### Results, first round

Share of games won. Copying and judging: 48 runs each. PPO: 5 runs each.

| Learns from | Moves spent | Unseen books | Longer books | Mean | Against all (paired 95% interval) |
|---|---:|---:|---:|---:|---|
| all but steps | 12,778 | 96.5 | 88.6 | **92.6** | +7.2 (+4.5 to +9.8) |
| all | 12,757 | 92.4 | 78.4 | 85.4 | |
| all but regret | 12,775 | 92.8 | 78.1 | 85.4 | +0.0 (-1.0 to +1.0) |
| copy, solving free | 10,062 | 93.9 | 67.6 | 80.8 | -4.6 (-9.3 to +0.0) |
| best only | 12,787 | 88.6 | 68.5 | 78.5 | -6.9 (-9.8 to -4.0) |
| all but allowed | 12,746 | 88.3 | 67.5 | 77.9 | -7.5 (-9.6 to -5.5) |
| copy | 12,686 | 66.8 | 28.7 | 47.7 | -37.7 (-41.7 to -33.6) |
| any win in time | 13,122 | 63.0 | 29.8 | 46.4 | -39.0 (-43.3 to -34.7) |
| all but best | 12,883 | 13.7 | 9.6 | 11.6 | -73.8 (-82.8 to -64.8) |
| progress | 300,348 | 98.9 | 94.0 | 96.4 | +9.8 (-9.6 to +29.1) |
| win | 300,173 | 96.7 | 87.4 | 92.0 | +5.4 (-14.2 to +24.9) |
| derived reward | 311,728 | 94.3 | 81.3 | 87.8 | +1.1 (-17.3 to +19.6) |

- **Learnable at low cost.** Judging every option reaches 85 to 93 with about 13,000 moves. PPO rewarded for the win stands at 70 after 20,000 moves and passes 90 after 50,000.
- **PPO gets there too.** With twenty times more moves it does as well, and with a hand-written progress reward it has the highest mean of all. The derived signals save experience here. They do not reach a higher score.
- **Not everything derived helps.** Teaching the number of steps to win makes students worse. The cost of a mistake adds nothing on top of the best moves. As a reward for PPO the derived signal is no better than the win alone, because solving eats most of its budget.
- **The most open signal taught least.** "Any win in time" rejects no solution that passes the test, and reaches 46. Accepting every best move, and not only one demonstration, is the better balance here.
- **By the rule,** `best` and `allowed` stay so far, `regret` and `steps` fail. `steps` costs least to leave out, so it is removed and the other three are tested again.

### Results, second round

Without `steps`, 48 runs each, every arm again tuned on seeds 100 to 103.

| Learns from | Unseen books | Longer books | Mean | Against all but steps (paired 95% interval) |
|---|---:|---:|---:|---|
| best, allowed | 97.0 | 89.9 | **93.5** | +0.9 (-0.5 to +2.3) |
| best, allowed, regret | 96.5 | 88.6 | 92.6 | |
| best, regret | 86.9 | 65.5 | 76.2 | -16.4 (-19.2 to -13.6) |
| allowed, regret | 14.7 | 11.8 | 13.3 | -79.3 (-89.0 to -69.6) |

`regret` fails again and is removed. Of the two that are left, `best` without `allowed` is the arm "best only" of the first round: 14.9 points lower (11.8 to 18.1). `allowed` alone was not run, because it says nothing about which move is good.

**What stays: all best moves, and which moves are allowed.** `bg.teach` now teaches these two by default. Continuous controls keep `best` and `regret`, which this study did not test.

## Part 2. Does an open signal teach a better method than the author's steps?

**Task.** [How much stock is needed at the start](../../behaviorgrad/programs/planning.py) so that a row of changes from -5 to 5 never runs out. The author wrote a loop from left to right. The problem can also be solved in parallel, because stretches can be joined in any grouping. The language finds this out itself: `bg.meaning` says that `stock` and `low` are facts about a stretch and that they are enough.

**Student that joins.** A small network that turns two pieces into one. What it remembers about a piece is up to it. Trained on rows of 2 to 8. Tested on 1,000 new rows of 8, 32 and 128, reading one by one, and in parallel (all neighbours at once, 7 rounds for 128).

| Arm | Reads in training | Is told |
|---|---|---|
| in order, answers | Left to right | The answer |
| in order, author's steps | Left to right | The answer, and stock and low after every change, as the author's loop has them |
| any order, answers | Random groupings | The answer |
| any order, slopes | Random groupings | The answer, and its slope along every change |
| any order, facts | Random groupings | The answer, and stock and low of every stretch it happens to form |
| any order, both | Random groupings | All of these |

The main measure is the share of rows of 128 answered exactly, each arm in its better way of reading.

**Student that attends.** An ordinary attention network that sees all 16 changes at once. It is told the answer only, the slopes too, the facts too (stock and low after every change, known by the last layer), or the facts on the author's schedule (each layer has to hold the state of the loop as it stands at that moment, a quarter of the row further). The last two teach the same facts. Only the schedule is prescribed. The main measure is the share of 4,000 new rows answered exactly.

**Tuning.** Learning rates .001, .003 and .01 on seeds 100 and 101. Every arm uses its own best rate.

**Runs.** Seeds 0 to 9, all arms with the same number of updates and rows.

**What would count.** "Open signals are better than the author's steps" only if any order, facts beats in order, author's steps with a paired 95% interval above zero. "Slopes help" and "facts help" only if they beat answers with the same reading in the same way. "Prescribing the schedule hurts" only if facts beat facts on the author's schedule in the same way.

### Results: the student that joins

Share of rows answered exactly. Mean of 10 runs, and the range.

| Told | 32, one by one | 32, in parallel | 128, one by one | 128, in parallel |
|---|---:|---:|---:|---:|
| in order, answers | 85.4 | 5.6 | 13.6 (3 to 47) | 2.2 (1 to 4) |
| in order, author's steps | 96.0 | 6.8 | 31.8 (11 to 68) | 2.8 (1 to 5) |
| any order, answers | 58.8 | 96.9 | 5.8 (0 to 18) | 53.5 (41 to 79) |
| any order, slopes | 42.5 | 100 | 3.6 (0 to 9) | 75.8 (48 to 97) |
| any order, facts | 73.8 | 100 | 14.8 (6 to 26) | 97.1 (90 to 100) |
| any order, both | 81.0 | 100 | 12.7 (0 to 35) | 99.9 (99 to 100) |

| Comparison on rows of 128 | Points (paired 95% interval) | By the rule above |
|---|---|---|
| any order, facts against in order, author's steps | +65.4 (+51.9 to +78.8) | Open signals are better than the author's steps |
| any order, slopes against any order, answers | +22.3 (+7.0 to +37.6) | Slopes help |
| any order, facts against any order, answers | +43.6 (+33.7 to +53.5) | Facts help |
| any order, both against any order, facts | +2.7 (-0.0 to +5.5) | Not shown |

- The same two facts teach a method for rows 16 times longer than any in training, or they do not. What decides it is whether they are tied to the author's order.
- **What this does not show.** Here the training asks for any grouping. It does not show that a student finds the parallel method when nobody asks. The student that attends tests that, and its runs are not finished.
- The student with the author's steps is also told the facts about single changes, which its loop does not need. If anything that helps it.

## Part 3. How firmly should a student be held to the known method?

**Question.** The author knows one way that works. It may be poor, and there may be better ones that nobody has listed. Is it better to teach that method, to use it as a hint and let go, or to show only what counts as right?

| Guide | What the student is told |
|---|---|
| method | At every moment the author's move is the only right one |
| relax | Every option is judged by the best way known so far. That starts with the author's way. The student's own way joins as soon as it wins |
| true | Only the result. It learns from its own wins and nothing else |

**Worlds.** None of the guides sees an exact solution.

- *sort five, sort six*: [write an algorithm](../../behaviorgrad/programs/sorting.py). Each move adds one compare-and-swap step. The goal says only that every input ends up sorted. The author knows bubble sort: 10 and 15 steps. The fewest possible are 9 and 12.
- *gate*: [a sledge in two dimensions](../../behaviorgrad/programs/gate.py) that has to back away, line up with a gate and break through. The author's way always works and needs 44 to 48 moves. Random play won 0 of 300 games.

**Budget.** The same number of simulated moves in each world for all guides, judging included: 300,000, 1,000,000 and 60 million. A run may stop earlier when its wins no longer get shorter.

**Runs.** Seeds 10 to 19. Seeds 0, 1, 100 and 101 were used while building. Sorting is judged on its one start, the gate on 200 new starts.

**What would count.** "Letting go beats the method" in a world only if relax needs fewer steps than method, with a paired 95% interval that excludes zero. "The hint is needed" only if relax wins more games than true, by at least 5 points and with an interval above zero.

### Results

Mean of 10 runs, and the range.

| World | Guide | Games won | Moves needed | Different algorithms | Moves simulated |
|---|---|---:|---:|---:|---:|
| sort five | method | 100% | 10 | 1 | 8,193 |
| sort five | relax | 100% | **9** | 9 | 120,419 |
| sort five | true | 100% | **9** | 10 | 117,658 |
| sort six | method | 100% | 15 | 1 | 30,551 |
| sort six | relax | 100% | **12** | 10 | 580,900 |
| sort six | true | 100% | 12.5 (12 to 13) | 9 | 311,746 |
| gate | method | 99% | 45.6 (45.1 to 47.0) | | 43,630,391 |
| gate | relax | 100% | **37.1** (35.6 to 38.0) | | 60,947,987 |
| gate | true | 0% (0 to 0.5%) | | | 60,006,400 |

| Comparison (paired 95% interval) | sort five | sort six | gate |
|---|---|---|---|
| moves needed, relax against method | -1, in all 10 pairs | -3, in all 10 pairs | -8.5 (-9.1 to -8.0) |
| games won, relax against true | 0 | 0 | +100 (+99.8 to +100.1) |

- **Letting go beats the method** in all three worlds. In both sorting worlds every relaxed run found an algorithm of the fewest possible steps.
- **The hint is needed** only at the gate, where luck almost never wins. In the sorting worlds the students without a hint did about as well. On six places 5 of 10 of them stopped one step short of the best.
- **There is no one right answer.** Ten relaxed runs wrote 9 different best algorithms for five places and 10 for six. Two that only swap the order of steps which do not touch each other count as one. All 60 algorithms were checked again without the language: each sorts every order of different numbers.
- **More parallel, without being asked.** Steps that do not touch each other can run at the same time. Counted that way, bubble sort needs 7 rounds for five places and 9 for six. The relaxed students' algorithms need 6 to 7 and 6 to 8. This was not in the protocol, so it is an observation, not a test.
- **It costs more.** Copying the method needs a tenth to a twentieth of the simulated moves in the sorting worlds. If the known method is good enough, copying is the cheap choice.
- **Limits.** Three small worlds, one small network each. Runs stop when wins no longer get shorter, so the student without a hint might still improve on six places with more patience. At the gate it played 1,024 games between updates and the others 64, because lost games teach it nothing. 37 moves are not the fewest possible there: tried-out plans find 28 on average.
