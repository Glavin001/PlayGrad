# BehaviorGrad

Write the rules of a task as a short Python program. The teacher comes with it: which moves were right, how much a mistake costs, what is still missing, how far the win is, a reward that cannot be farmed, slopes, and which examples to show. You write no rewards, labels or gradients.

What we are building next, and what counts as done: [roadmap](roadmap.md). What has been measured, in a few minutes: [overview](overview.md).

## Write your first program

```python
import behaviorgrad as bg

class Workshop(bg.Game):                  # a world: what there is, and what can be done
    trees = bg.Count(start=2)
    log = plank = handle = ore = tool = bg.Count()

    @bg.action
    def chop(s): bg.need(s.trees >= 1); s.trees -= 1; s.log += 1
    @bg.action
    def cut(s): bg.need(s.log >= 1); s.log -= 1; s.plank += 3
    @bg.action
    def burn(s): bg.need(s.plank >= 1); s.plank -= 1
    @bg.action
    def carve(s): bg.need(s.plank >= 2); s.plank -= 2; s.handle += 1
    @bg.action
    def mine(s): bg.need(s.ore < 2); s.ore += 1
    @bg.action
    def build(s): bg.need(s.handle >= 1 and s.ore >= 2); s.handle -= 1; s.ore -= 2; s.tool += 1

class MakeTool(bg.Machine):               # a task: every method is a stage and returns the next one
    game = Workshop

    def prepare(s):
        if s.handle >= 1 and s.ore >= 2: return "build"
    def build(s):
        if s.tool >= 1: return bg.WIN
        if s.handle < 1 or s.ore < 2: return "prepare"
```

Ask about any moment:

```python
>>> print(bg.signals(MakeTool, bg.task(MakeTool).start(trees=0, plank=2)))
prepare(trees=0, log=0, plank=2, handle=0, ore=0, tool=0)
  4 steps to win (exact)
  chop                          5  costs 1  not allowed: trees >= 1, off by 1
  cut                           5  costs 1  not allowed: log >= 1, off by 1
  burn                      never  loses the game
  carve                         4  best
  mine                          4  best
  build                         5  costs 1  not allowed: handle >= 1, off by 1; ore >= 2, off by 2
  to build: handle >= 1, off by 1; ore >= 2, off by 2
```

Check that it will teach, then teach:

```python
print(bg.report(MakeTool))        # or: python -m behaviorgrad report workshop
taught = bg.teach(MakeTool)       # wins 100% of games, taught by an exact solution
bg.play(MakeTool, taught.choose)
```

## The gradient

The student does not have to copy a perfect player. The program can calculate which way to change *this* student so that it wins more often, or sooner:

```python
>>> t = bg.task(MakeTool)
>>> print(bg.gradient(MakeTool).at(t.start(trees=0, plank=2, ore=2)))
prepare(trees=0, log=0, plank=2, handle=0, ore=2, tool=0)
  win value 0.3859, visits 0.0943
  carve  gradient +0.4322  win value after it 0.8182  odds 16.7%
  chop   gradient -0.0116  win value after it 0.3744  odds 16.7%
  ...
  burn   gradient -0.3859  win value after it 0.0000  odds 16.7%
```

| Word | Meaning |
|---|---|
| Win value of a state | Average of 0.97 ^ (moves until the win), if the student plays on with its present odds. Never winning counts 0 |
| Gradient of a move | Win value if this move is made now, minus the win value of the state |
| Visits | How often the student gets into this state. A visit after k moves counts 0.97 ^ k |

`visits x odds x gradient` is the derivative of the win value at the start with respect to the student's raw output for that move. The rules run exactly. Nothing is softened, and no reward is written.

```python
taught = bg.teach(MakeTool, guide="gradient")
bg.gradient(MakeTool, taught)                     # the gradient for the student as it is now
```

**Use it when the student sees less than the solver.** In [`Doors`](../behaviorgrad/programs/doors.py) a prize is behind one of two doors, and a note says which. The best moves never include reading the note, because a player who knows everything does not need it. A student that learns best moves wins half of its games. A student that learns from the gradient reads the note and wins all. `bg.teach(Doors)` picks the gradient by itself, because it finds states that look the same to the student but need different moves.

What it takes to finish five tasks, median of 10 runs each ([all measurements](research/gradient.md#main-measurement)):

| Task | Simulated moves: PPO, from rewards | Best moves | Gradient |
|---|---:|---:|---:|
| `Deliver`, a reward machine with chance | 2,456 | 1,402 | **140** |
| `Doors` | 2,043 | never | **24** |
| `Adder`, written addition | never | 206,026 | **204,000** |
| `JustGo`, a cart that has to back away first | 3 of 10 runs | 112,164 | **99,405** |
| Recipe books, a new one every game | 25,881 | 10,780 | **4,215** |

- "Never" means in none of 10 runs within 1,000,000 simulated moves, 20,000 updates or 10 minutes.
- **Fewer moves are not fewer seconds.** Every new gradient is calculated for all listed states. Books took 53 seconds with the gradient and 26 with best moves.
- If the student sees everything and time counts, best moves are the better choice. They are the default there.

For a calculation, the gradient says how the result changes with every input:

```python
>>> print(bg.gradient(trip, SA=2, SB=6, AB=1, AT=7, BT=3))
result 6. One more of an input changes it by
  SA: +1
  SB: +0
  AB: +1
  AT: +0
  BT: +1
```

Whole numbers, flags and choices that run into `//`, `%`, a comparison or a position have no derivative there. `bg.gradient` then says `none` and names the line. [What every building block does](building-blocks.md).

### Every step of a calculation

Between two decisions a program is a smooth formula, and there a slope is exact. So the language cuts a calculation at every decision: `min`, `max`, `abs`, `if`, `//` and `%`. For each of these **steps** it writes down four things: what every option gives, which numbers it read, the slope for each of them, and the result. The program calculates all of this anyway, so it costs no extra runs.

```python
@bg.rule
def shortest(slow: bg.Many(bg.Real(1, 5, "min per km"), over=ROADS)):       # slow[i, j], one number for every road
    first = [0]                                                             # first[j]: the fastest time to place j
    for j in range(1, 7):
        first.append(min(first[i] + slow[i, j] * (j - i) ** .8 for i in range(j)))
    return first[6]
```

`print(bg.gradient(shortest, slow=…))` ends with the last step. Taking the road from place 5 counts:

```
first[6] = 10.71   (natural.py:115 min)
    option 0 gives 16.35   from first[0] = 0 (+1), slow[0,6] = 3.9 (+4.19)
    option 1 gives 13.36   from first[1] = 4.3 (+1), slow[1,6] = 2.5 (+3.62)
    option 2 gives 14.71   from first[2] = 5.92 (+1), slow[2,6] = 2.9 (+3.03)
    option 3 gives 16.62   from first[3] = 5.057 (+1), slow[3,6] = 4.8 (+2.41)
    option 4 gives 14.68   from first[4] = 7.19 (+1), slow[4,6] = 4.3 (+1.74)
  > option 5 gives 10.71   from first[5] = 7.61 (+1), slow[5,6] = 3.1 (+1)
```

You can also **play this program as a game**, with the same questions and rewards that the student gets, and compare every step with the student and the right answer. Download [the folder](demo/shortest-way) and open `index.html`.

`bg.teach(shortest, budget=10)` runs the program on 10 random inputs and teaches a student from the steps of these runs. This student **works through the steps by itself**. For each option it finds the numbers it needs in its memory, calculates the result, picks an option, and writes the result into its memory for later steps. While it works it gets no right result.

| Program, 10 trainings each | Runs | Error before | Error with steps | On larger inputs than taught |
|---|---:|---:|---:|---:|
| Shortest way, 7 places | 10 | 1.73 | **0.006** | 0.039 (10 places) |
| Matching two rows of 5 numbers | 10 | 1.67 | **0.006** | 0.009 (rows of 8) |
| Best stretch of 10 numbers | 50 | 0.44 | **0.002** | 0.003 (15 numbers) |
| Project plan with 8 tasks | 50 | 0.18 | **0.001** | 0.020 (12 tasks) |
| Never two neighbours, 10 numbers | 50 | 0.25 | **0.003** | 0.008 (15 numbers) |
| Cheapest order for 5 matrices | 50 | 0.19 | **0.003** | 0.007 (7 matrices) |
| Income tax | 50 | 0.024 | **0.001** | |
| Knapsack with 5 things | 50 | **0.14** | 0.17 | 0.55 (7 things) |

Error is the average distance from the right result on new inputs, divided by the standard deviation of the results. 0 is perfect, a constant answer gets about 0.8. [The study, with its predictions and failures](research/steps.md).

- **It is the default for a rule.** `bg.report(rule)` says before any training which lines cannot be learned this way. If there is one, `bg.teach` uses results and their gradient, as before.
- **What cannot be learned in steps:** a place in a list that no simple formula of step and option gives, as in the knapsack, where it depends on a weight, and `x % y` with many different `y`.
- **The student is told** the list of steps, how many options each has, and the fixed numbers in the formula of an option, here `(j - i) ** .8`. It has to learn which numbers to read, what to calculate with them, and which option counts.
- **Simple rules come before networks.** For each part of the student, `bg.teach` first looks for the simplest rule that gets every lesson right: a formula for the place, a straight line that follows from the gradient, the smallest or largest option. Such a rule also holds for much longer inputs and much larger numbers. A network learns only what is left over, such as a product of three sizes. If nothing is left over, there is no training at all, and the student consists of the rules it found. The table above is from before this change, with networks only. After 50 additions of 5-digit numbers the student adds 100-digit numbers without a mistake. [Measured on 14 programs, with and without the gradient](research/longer-inputs.md).
- **Ask about a longer input:** `taught.steps.answer(add(20), a=[...], b=[...])` for a program `add(n)` that was taught with fewer digits.

#### Write it as you like

`if` or `min`, a list, a dict or two names that swap, a loop or a function that calls itself: the framework follows ordinary Python by itself. A name, a list element or a dict entry that holds something calculated from the inputs gets a place in the student's memory. An `if` becomes one step for every name that differs between its sides.

Your own functions may stand beside the rule or in another file. They are followed too, also with several `return`s:

```python
def better(new, old):
    if new < old:
        return new
    return old
```

Tested with 14 ways of writing 7 calculations, 50 runs and 10 trainings each: the error was at most 0.011 in every training, and at most 0.034 on inputs 1.5 times as large. [The study](research/natural.md). A student that sees only the results of the same 50 runs has 0.29 to 0.92 on average, and 0.02 on the tax. [The comparison](research/results-alone.md).

Some code keeps several ways, one for every answer of the `if`. A few are fine, more than 512 are not. `bg.report(rule)` then names the line and the reason:

| Code | What happens | Write instead |
|---|---|---|
| `break` or `return` on one side of an `if` in a loop | One way for every round in which it can end | A name that remembers it: `done = done or x > 3`, then `if not done:` |
| A list that gets longer on one side of an `if` only | Every such `if` doubles the ways | `append` on both sides, for example `x if x > 0 else 0` |
| `math.inf` as a result for some inputs only | It stops and names the line | A number larger than every result, such as 999 |
| One list with two names, changed under both | The names are not followed, and every `if` doubles the ways | One name, or a copy: `b = list(a)` |
| `try`, `with`, `match`, `:=`, `yield`, `global`, a class inside the rule | The names are not followed, and every `if` doubles the ways | `if` and ordinary names |
| The same in a function that the rule calls, or a function from a library | This function runs as it is. Every question about the inputs in it doubles the ways | A function of your own |
| A function that calls itself until an input decides to stop | It does not end | A whole number that counts down: `f(n - 1, x)` |

**No gradient contains a jump.** Where `a // b` goes from 2 to 3, the slope is 0 on both sides. `bg.report(rule)` calculates how much of the change of the result is missing from its gradient. Up to 100% the gradient lowered the mean error in 67 of 71 programs of two blocks. Above 100%, as with `a % b`, results alone taught better in 6 of 6, so `bg.teach` leaves the gradient out there, unless you write `guide="gradient"`. [How this was measured](research/gradient.md#when-to-leave-the-gradient-out).

| Program | How the gradient is calculated | Kind |
|---|---|---|
| Up to 200,000 states | For the list of all states | exact |
| Up to three continuous quantities with a range | On a grid. Checked in real games after every round | estimated |
| A new world every game, such as a new recipe book | Every game is listed from its own start | exact |
| Anything larger | Not at all. It says why, and the other guides still work | |

## Look at it

This writes a page for the browser, from the program alone:

```python
bg.draw(MakeTool, "tool.html")    # or: python -m behaviorgrad draw workshop
```

| Program | The page shows first | Below it |
|---|---|---|
| Continuous control | Three signals as 3D landscapes, with 80 students released on each: reward for winning only, the plain slope, and looking ahead | Flat maps with exact values: steps to win, which way to push |
| A game | Every way to win. A slider goes from random play to following the signal, a switch from all best moves to one demonstration | Every option at every moment, how strong the signal is far from the win |
| A rule | The result over two inputs, coloured by what decides it | Result and slope along every input, with kinks and jumps at their exact place |

Two continuous quantities are needed for the landscapes, and at most 400 states for the ways to win.

A plain `goal(s)` in the game is enough when there are no stages. `lost(s)`, `see(s)` (what the student sees), `coach(s)` (a controller you already have), `setup(s)` (first values that depend on each other) and `limit` are optional.

## The language

| Write | Meaning |
|---|---|
| `bg.Count(low, high, start=)`, `bg.Real`, `bg.Choice`, `bg.Flag`, `bg.Many(kind, n)` | What a value can be. `bg.Many(kind, over=places)` names the place of each number: `slow[0, 1]`. `start` is a value, a `(low, high)` pair or a list to draw from |
| `@bg.action` | Something the player can do. Its arguments say what they can be. It can return what it costs |
| `bg.need(...)` | The action is refused unless this holds. Put needs first |
| `bg.chance(p)` | True with probability p |
| `@bg.rule` | A calculation. Arguments before the `*` are shown to the student. Choices after it have to be worked out |
| `@bg.check` | What makes an answer right. The question before the `*`, the answer after it, `bg.need` for each condition |
| `bg.step(name=value)`, `bg.max(a=…, b=…)` | Name steps, and what can be the limiting one |
| `bg.table(outside=bg.INF)` | A dict that also says what is read outside of it: `best[i, j] = …`. Otherwise an ordinary list or dict does the same |
| `bg.min({i: … for i in …})` | The smallest of many, with a name for each option. Without names `min(…)` does the same. `bg.max` too |
| `bg.opaque` | Wraps code that cannot be looked into. Only what-ifs work through it |
| `bg.outside(f)` | One step of a rule that comes from outside, such as a simulator. The student gets its result and its gradient, and learns it with a network. A JAX function needs nothing more. For any other: `bg.outside(f, gradient=slopes, gives=4)` |

`if`, `and`, `or`, `min`, `max`, `abs`, loops, lists, dicts and functions are ordinary Python. In place of `math.sin` write `bg.sin`.

One definition runs in four ways: as plain Python, on numbers that remember where they came from, along every way through its `if`s, and as a compiled JAX batch. The tests check that they agree.

## What you get

| Call | Gives |
|---|---|
| `bg.signals(program, state)` | Every option judged: allowed or what is missing, steps to win, the cost of a mistake, all equally good moves |
| `bg.review(program, moves)` | A game replayed: each mistake, the first fatal one, the way back from the others |
| `bg.Reward(program)` | A reward for any reinforcement learner. It never changes which policy is best |
| `bg.relabel(program, state, move)` | One experience as it would have looked in every other stage |
| `bg.lessons(program, starts)` | The fewest starts whose best play contains every different decision |
| `bg.gradient(program, student)` | The win value of a student, and the gradient of every move in every state. For a rule: the slope of the result for every input, and in `.steps` every decision with all its options |
| `bg.report(program)` | Will this teach, and what is broken |
| `bg.draw(program, file)` | A page with the signals and slopes. `moves=` shows a given game, for a rule `saw=24` fixes an input |
| `bg.teach(program, guide=…)` | A trained student, with its cost |
| `bg.missing(check, …)` | The conditions an answer does not meet, and by how much |
| `bg.trace`, `bg.slope` | Steps, the limiting input, and the slope to each side: smooth, kink or jump |
| `bg.laws`, `bg.same`, `bg.meaning` | What holds however the answer is computed, see below |
| `bg.accepts(program, solutions)` | Which signals would reject another correct method |
| `bg.follows(program, student, ways)` | Which known way a student uses, or whether it found its own |
| `behaviorgrad.reading.Reader(program)` | Any moment of any game of whole quantities in one common form, without names, so that one student can learn many programs |
| `bg.rivals`, `bg.question` | Which wrong rules still fit the examples, and the question that separates them best |

## Where the judgement comes from

`bg.teach` takes the first that works. `kind` says what a number is worth.

| Teacher | For | Kind |
|---|---|---|
| `bg.solve` | Worlds that can be listed, up to about 200,000 states | exact |
| `bg.Search` | Larger ones, looking ahead from each state | exact if everything nearer was seen, otherwise estimated |
| `bg.Grid` | Up to three continuous quantities with a range, four with more `cells` | estimated |
| `bg.Coach` | Anything with a `coach(s)` | estimated, a bound |
| `bg.Tries` | Larger continuous worlds. Tries many plans in the real program and keeps the best | estimated, a bound |
| `bg.Stages` | When nothing else fits. Differentiates the program through time | surrogate |

A coach and tried plans only know some ways to win. There the student's own way joins them, and where it wins in fewer steps it becomes the new standard. With a coach that needs 10 moves, students end at the proven best of 6. With `bg.chance` this is off, because one lucky game proves nothing.

"The richest possible signal" is literally true only for the exact kind.

## What makes a signal learnable

These choices were measured. They are why the defaults are what they are.

- **Tell the student about every option.** One played game only says something about the moves that were made.
- **A small gradient is not a useless one.** On a recipe with 20 moves the gradient of winning, as it reaches the student, is down to 0.00002 halfway. An earlier version of this page therefore called it too small to use. That was wrong: its direction is exact, only its size is small. `guide="gradient"` takes a step of the same size in every state. A lock that needs 24 right moves in a row has a win value of 0.00000000000004 for an untrained student, and it still learns to open it, if it sees every position as an input of its own. If it sees the position as one number, it needs a learning rate of 0.003 and thousands of updates.
- **Judge a move as if the rest is played well.** So a mistake is charged to the move that made it.
- **Never play equally good moves off against each other.**
- **Teach all best moves, and what is allowed. Nothing more.** On unseen recipes these two signals did as well as all four together, or better. The number of steps to win made students worse, the cost of a mistake added nothing. [The study](research/behaviorgrad.md#part-1-do-derived-signals-teach-something-general).
- **Mix what other tasks teach apart.** Students that practised some mixtures of known moves also won more mixtures they had never seen, with the same number of programs. [The study](research/composition.md).
- **Many programs, and time.** With 512 programs a student that judges every option keeps getting better at new programs of a known kind. One that copies solutions stops. A wholly new kind of program stays hard for both. [The study](research/many-programs.md).
- **Comparisons remember by how much they were missed.** A hard goal such as `9 <= x <= 11` has slope 0 everywhere outside it, but it still knows that 4 is 5 short.
- **Stages matter when nothing can look ahead.** A cart has to back away from a door before it can break through. Through time, it learnt this from two stages 12 times out of 12. From the distance to the goal alone, at most 1 run in 12 learnt it and kept it, under any scoring rule tried.
- **Through time, average over the whole run and stop gradients at a change of stage.** This was the only one of six scoring rules that solved the task and kept it solved in 12 of 12 runs under all 8 variations of scaling, combination and starting states.
- **A slope can exist everywhere and still teach the wrong thing.** The slope of the distance to the door always says forward, into the closed door. `bg.report` names such a slope, and `bg.teach` uses slopes only when it cannot look ahead. In a world with four quantities, too many for a grid, students taught by the slope never won. Taught by trying out plans, they won, without a stage or a hint about the detour.
- **With a few quantities, looking ahead beats writing stages.** The grid finds the detour by itself, in 27 steps. The hand-written stage takes 30.

## Leaving the method open

**Write down what is true. Give what you know about the method as a hint.** You do not know every good way to solve the problem, and a student may find one that you would not have thought of: shorter, in parallel, or in another order.

| True, always taught | A hint, students may leave it behind |
|---|---|
| `goal(s)`, `lost(s)`, `bg.WIN`, a move that is refused | Stages, `coach(s)`, `ways=[...]` |
| The conditions of a `bg.check` | Known answers |
| The result of a `bg.rule`, its slopes, laws and facts | The order of your loop, a counter, any other habit |

### How firmly to hold the student: `guide`

| `bg.teach(program, guide=…)` | The student is told |
|---|---|
| `"relax"`, the default | Every option is judged by the best way known so far. Your way comes first, and the student's own joins as soon as it wins. All equally good options are right. If states look the same to the student but need different moves, this is `"gradient"`. For a rule it is `"steps"`, if every line can be learned that way |
| `"true"` | Only the result. It learns from its own wins. Enough if random play wins now and then (`bg.report` shows how often) |
| `"method"` | Do as I do: one move is right. For procedures that have to be followed |
| `"gradient"` | What makes this student win more often, or sooner, as it plays now. No way of playing is given, neither yours nor a perfect one. See [the gradient](#the-gradient) |
| `"steps"` | Only for a rule. Every decision with all options, the numbers read and their slopes. See [every step](#every-step-of-a-calculation) |

In [this program](../behaviorgrad/programs/sorting.py) students write a sorting algorithm. The goal says that every input ends up sorted, and the author only knows bubble sort. Held to the method, students write its 10 steps for five places. With `"relax"` all 10 test runs found 9, which is the fewest possible, and they wrote 9 different algorithms. [How the three guides compare](research/behaviorgrad.md#part-3-how-firmly-should-a-student-be-held-to-the-known-method).

### Any right answer: `bg.check`

For questions that are answered in one go, state the conditions and nothing else:

```python
@bg.check
def detour(rock: bg.Many(bg.Real(-.4, .4), 2), size: bg.Real(.2, .5), *, path: bg.Many(bg.Real(-1, 1), 6)):
    for a, b in parts(path):
        bg.need(apart(a, b, rock) >= size, "the path touches the rock")
    bg.need(length(path) <= 2.6, "the path is too long")
```

```python
>>> bg.missing(detour, rock=[0, 0], size=.3, path=[-.5, 0, 0, 0, .5, 0])[0]
the path touches the rock, 0.3 short
>>> student = bg.teach(detour, ways=[above], budget=200_000)
>>> print(student)
right on 94% of new questions, taught by the conditions and known answers
```

- A right answer is never pushed anywhere, whoever found it.
- A wrong one is pushed towards meeting the conditions, and towards the *nearest* known answer that is right.

Always passing above the rock is right for about 7 of 10 rocks. Students that copy it stay there. With the conditions as judge they also use the other side, which nobody showed them.

### What did it settle on: `bg.follows`

```python
>>> print(bg.follows(detour, student.choose, dict(above=above, below=below)))
94% right. like above: 0%, like below: 0%, its own way: 94%
```

This student was shown one way and uses neither of the two we know. That is information, not a grade. Only the 94% counts.

### Facts and habits of a calculation

A `bg.rule` states the result by computing it, so it always shows one method. The language sorts out which of its steps belong to the problem:

```python
@bg.rule
def reserve(change: bg.Many(bg.Count(-5, 5), 4)):    # how much stock is needed at the start?
    stock = low = count = 0
    for c in change:
        stock = stock + c
        count += 1
        if stock < low: low = stock
        bg.step(stock=stock, low=low, count=count)
    return -low
```

```python
>>> print(bg.meaning(reserve))
166 stretches, 55 meanings
facts: stock, low (enough to continue from any point)
only the author's method: count. [1] and [2, 3, -4] mean the same, but count differs
```

Two stretches of a row mean the same if no surrounding can tell them apart. Every correct method has to tell different meanings apart, and none has to tell more. That sorts the named steps:

- **Facts** follow from the meaning. Any correct method can answer them, so they are safe to teach.
- **Habits** of the author do not. Teaching them would prescribe the method.

The meaning of two joined stretches depends only on their two meanings, in any grouping. That is what makes parallel methods possible, and the student can be taught it by asking about stretches in random groupings.

Check it with real alternatives:

```python
>>> print(bg.accepts(reserve, dict(tree=…, backwards=…, prefixes=…)))
answers: accepts 3 of 3 correct solutions
slopes: accepts 3 of 3 correct solutions
laws: accepts 3 of 3 correct solutions
meaning: accepts 3 of 3 correct solutions
steps: accepts 0 of 3 correct solutions. Rejects tree, backwards, prefixes
```

For a game, `accepts` takes functions from a state to a move. `the best options` accepts every fastest way to win, `one perfect game` only the demonstrated one. `bg.lines(solution)` counts how many best games there are: 10 in the workshop. `bg.either_order` lists moves that do not depend on each other.

`bg.laws(rule)` tries out relations such as "the order of x does not matter" or "doubling all times doubles the result". A law that breaks comes with the pair that breaks it. `law.kept_by(network)` measures how often a trained network respects it.

Laws and meanings are found by trying to break them. That is evidence, not a proof.

## Thousands of programs at once

To train on many programs, every one of them has to be solved. `bulk` turns the rules of each into data, and solves them all together, on a GPU if there is one.

```python
from behaviorgrad import bulk

solved = bulk.solve([Shop, Workshop, ...])       # solved.far[p, s], solved.next[p, s, move], solved.state[p, s]
quantities, options, pairs = bulk.read(solved)   # what a student reads
print(bulk.Rules(Shop).show())                   # what every move does, when it is allowed, and when it wins
```

`Rules` holds what the rules mean, exactly. It never tries values out. For a swap it says `a = b, b = a`, and with the goal `b >= 6` that the swap wins if `a >= 6`.

It takes games whose quantities are whole numbers with a range, whose moves cost 1 and use no chance, and that have one stage. For anything else it says what does not fit. [How fast it is](research/speed.md).

## Limits

- Exact judgement needs a world that can be listed. The rest is estimated, and says so.
- Several loops or many independent `if`s in one action of a game multiply the ways through it. The limit is 512. In a `bg.rule` an `if` normally becomes one step and does not count.
- A solver sees the whole state. If `see(s)` hides something that matters, best moves can teach the wrong thing. `bg.teach` then uses the gradient, unless you name a teacher, and `bg.report` says how often such a student would win. If there is nothing to find out, no signal helps.
- `see(s)` shows one moment. A student that has to remember what it saw needs the memory as a quantity of the program, like `read` in `Doors`.
- `bg.Grid` needs ranges and, like `bg.Tries`, does not handle `bg.chance`.
- "Best" means fewest steps, or lowest cost if actions return one. If another yardstick matters, let the actions return it.
- `bg.check` needs answers made of `bg.Real`. For answers made of choices write a game with one move per choice.
- `bg.Tries` finds a detour only if some of its plans happen to win or come close. `plans`, `rounds` and `pieces` control how hard it looks.
