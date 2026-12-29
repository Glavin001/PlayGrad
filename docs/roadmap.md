# Roadmap of BehaviorGrad

Read this before starting work. It says what we are building, what counts as done, and what comes next. How the language works: [behaviorgrad.md](behaviorgrad.md).

## The goal

We're building a language in which you write a program freely in Python and add our notation only where Python can't say what you mean. From that program we automatically get signals that a model learns from effectively.

- **The author writes** what only they can know: input ranges (`bg.Real(1, 5)`), chance, what the student has to decide, when a move is allowed, and stages, winning and losing.
- **The framework converts by itself** what Python already says: `if`, `min`, loops, names, lists, functions.
- **A convention has to earn its place.** If it only repeats what the code already says (such as having to use `bg.table`), that's a gap in our framework.
- **It has to say what it can't convert**, name the line, and say what to write instead.

We drifted before because this goal never became a checklist with pass marks. This roadmap fixes that.

## Milestone 1: MVP

**Claim to prove:** you write a small program naturally, add only what Python can't say, and a small model learns it from 50 runs, much better than from the results alone.

**Definitions for all items**

- *Error* = average absolute error on new inputs, divided by the standard deviation of the correct results. 0 is perfect; always giving the same answer is about 0.8.
- *Passes* = at least 9 of 10 trainings with different seeds meet the threshold, with default settings and 50 runs.
- An item is ticked only if the feature is in the library, covered by tests, and the roadmap links the command, the commit and the results. A trial outside the library doesn't count.

| | Item | Acceptance criteria | Status, checked on 2026-12-29 |
|---|---|---|---|
| ☐ | **1. Natural Python** | All 14 versions of the 7 test calculations (stock, best stretch, no neighbours, shortest way, tax, matching, matrices) have an error of at most 0.02, without `bg.table` | **1 of 14** in the library, the tax (0.001). 8 fall back to a weaker method (0.16 to 0.51), 5 stop with an error. One training each |
| ☐ | **2. Larger inputs** | The same versions have an error of at most 0.05 at about 1.5 times the practised size, without more training. Tax has no size, so it is exempt | **0 of 13** in the library. Written with `bg.table`, 6 of 7 programs manage it on average over 10 trainings with 10 runs ([results](research/steps.md#results)). With 50 runs, 1 of 4 trainings on the shortest way missed it with 0.053 |
| ☐ | **3. Places that depend on a value in the code** | The knapsack, and one other such program chosen in advance (for example coin change), pass items 1 and 2 | Knapsack fails: 0.14 at the practised size. The second program is not chosen yet |
| ☐ | **4. Games** with rules, chance, stages and hidden information | Every game in `behaviorgrad/programs/` wins at least 95% at the practised size. Say where a hint is needed, and how many simulated moves it takes | **13 of 14** pass with 10 trainings each ([command, commit and results](research/games.md)). `Clumsy`, the gate with a coach, fails with 0 of 10: the default budget ends after one round. With 60 million simulated moves instead of 1 million it wins 10 of 10. `Through`, the same gate without a hint, just passes with 9 of 10 and takes about 1.0 billion. No game needs a hint to pass. The others take 24 to 454,532 simulated moves |
| ☐ | **5. Clear report** | For 20 programs we can't convert, the report names the line and what to write instead, before training. No false alarms on the 14 versions. `bg.teach` never switches to a weaker method without saying so | Partly built, not tested this way. Today it stops 13 of the 14 versions |
| ☐ | **6. Better than results alone** | At most a tenth of the error of `guide="true"`, with the same runs and seeds, for every program in items 1 and 3. State that our student is told the list of steps and the baseline isn't | Shown for one program: 0.005 instead of 0.81 on the shortest way with 50 runs, written with `bg.table` |
| ☐ | **7. Programs we didn't write** | At least 16 of 20 pass items 1, 2 and 6 | Not started |

**Existing programs must not get worse:** all current tests pass, and programs that work today still meet items 1 and 2.

**Rules for item 7, the deciding test**

1. Pick the 20 programs from an outside collection, for example CLRS, before trying any of them. Commit the list, the source, how they were picked, input ranges, sizes and seeds.
2. Don't leave out a program because we expect it to fail. If one doesn't return a single number, define beforehand which number counts.
3. Rewrite them in natural Python with our notation. Don't adjust them until they work.
4. Freeze the framework at a named commit before the test.
5. Report all 20 results, including failures.
6. After any fix, these 20 are used up as a test. A new test needs 20 new programs.

**What the result means:** 16 or more: worth building on. 10 to 15: the failures become the next to-do list. Fewer than 10: stop and rethink the approach with the owner.

**Order:** 1 and 2 together, then 3, 5, 6, 7. Confirm 4 along the way.

## Later milestones

These are proposals. None starts without the owner's approval. The acceptance criteria are written and agreed before the work starts.

- **Milestone 2, more kinds of programs:** numbers far outside the practised range; exact answers at larger sizes built into `bg.teach`; places that depend on the inputs; `x % y` with a changing `y`; calculations with hidden choices; tasks with many right answers, such as the path past a rock, without showing a known way.
- **Milestone 3, one model for many programs:** new programs, new sorts of moves (56% today, trained on 8,192 programs) and whole new kinds (13%, from an earlier study with 512 programs); a student that finds out the next step by itself.
- **Milestone 4, larger models and worlds:** language models and large physics worlds.

### Later: ideas noted along the way

Nothing yet.

## Working rules

1. Every experiment and commit names the roadmap item it serves.
2. If something doesn't help tick an item, ask the owner first. Note good ideas under "Later" instead of following them.
3. Set thresholds before measuring. Never change them afterwards without the owner's agreement.
4. Update the status in the same commit as the work, including failures.
5. Progress is reported with the checklist: what is ticked, what changed, what is next, what is blocked.

## Log

Items ticked, thresholds changed with the owner's agreement, and decisions.

- **2026-12-29** Roadmap created. Every status and number was checked against our own results. No threshold was changed.
- **2026-12-29** Open, waiting for the owner's decision: item 6 can't be passed on programs that are easy to learn from results alone. On the tax, `guide="true"` already gets 0.011 to 0.032 with 50 runs, so a tenth of that is 0.001 to 0.003. The same can happen in item 7.
- **2026-12-29** Decision: BehaviorGrad goes into `main` on its own, as one commit, so that work can continue in parallel. Its single commits stay readable in [pull request 2](https://github.com/Glavin001/PlayGrad/pull/2), also those that the research documents name.
- **2026-12-29** Item 4 measured with 10 trainings of each of 14 games: 13 pass, `Clumsy` fails. Not ticked, no threshold changed. Open, for the owner: whether to raise the default budget for games with a coach.
