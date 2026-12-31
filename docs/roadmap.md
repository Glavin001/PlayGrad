# Roadmap of BehaviorGrad

Read this before starting work. It says what we are building, what counts as done, and what comes next. How the language works: [behaviorgrad.md](behaviorgrad.md). New here? Start with the [overview](overview.md).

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

| | Item | Acceptance criteria | Status, checked on 2026-12-30 |
|---|---|---|---|
| ☑ | **1. Natural Python** | All 14 versions of the 7 test calculations (stock, best stretch, no neighbours, shortest way, tax, matching, matrices) have an error of at most 0.02, without `bg.table` | **14 of 14**, each in 10 of 10 trainings. Highest single error 0.0101. Before: 1 of 14, the tax ([results](research/natural.md#results), [commit](https://github.com/Glavin001/PlayGrad/commit/e409690), [command](research/natural.md#protocol-written-before-the-runs), [tests](../tests/test_bg_natural.py)) |
| ☑ | **2. Larger inputs** | The same versions have an error of at most 0.05 at about 1.5 times the practised size, without more training. Tax has no size, so it is exempt | **13 of 13**, each in 10 of 10 trainings. Highest single error 0.0337. Before: 0 of 13. The student is told the fixed numbers in a formula, such as `(j - i) ** .8` ([results](research/natural.md#results), [commit](https://github.com/Glavin001/PlayGrad/commit/e409690), [command](research/natural.md#protocol-written-before-the-runs), [tests](../tests/test_bg_steps.py)) |
| ☑ | **2b. Much longer inputs** | **(1)** Addition, practised with 50 runs and at most 5 digits: every digit right in at least 99% of new problems with 10, 20, 30, 40, 50 and 100 digits. **(2)** The 13 versions of item 2: an error of at most 0.05 at 5 and at 10 times the practised size, without more training. **(3)** Both are also measured without the gradient, and addition also with a network that reads digit by digit and sees only the results. While building, only 20 digits and 5 times the size are looked at. The rest is asked once, at the end | **Both met.** (1) 100% at every length up to 100 digits, 14,000 of 14,000 answers, 10 of 10 trainings. (2) **13 of 13**, each in 10 of 10 trainings, highest single error 0.0126. (3) Without the gradient: addition and 12 versions are just as good, **matrices fail** with 1.33 instead of 0.0065 at 10 times the size. Reading digit by digit: 0% from 10 digits on with 50 runs, 83% at 100 digits with 5,000 runs. In addition and 12 of the 13 versions the student consists of rules found in the lessons, not of a trained network ([results](research/longer-inputs.md#results), [commit](https://github.com/Glavin001/PlayGrad/commit/8bf0ed9), [command](research/longer-inputs.md#protocol-written-before-the-runs), [tests](../tests/test_bg_simple.py)) |
| ☐ | **2c. Does the gradient save runs when a network has to learn?** A step is one block without a simple formula, a simulator step with drag and collisions. Does the gradient let the same network learn it from far fewer runs, and stay accurate over simulations 10 times as long? | *Proposed, not confirmed.* For springs with 12 numbers in, networks only, at 10 times the length, error at most half that of the best straight line: without the gradient at least **10 times as many runs** in at least 9 of 10 trainings. **Stop rule:** if the median factor is below 3, we stop calling the gradient the main advantage and focus on showing steps. Tanks with 12 numbers in confirm the result ([all outcomes](research/one-block.md#proposed-marks)) | **Built, not measured.** Seen while building at 5 times the length, two trainings: factor **1.8** on springs, **5.0** on tanks. We expect the mark not to be met and the stop rule to apply ([protocol](research/one-block.md), [tests](../tests/test_bg_one_block.py)) |
| ☐ | **3. Places that depend on a value in the code** | The knapsack, and one other such program chosen in advance (for example coin change), pass items 1 and 2 | Knapsack fails: 0.14 at the practised size. The second program is not chosen yet |
| ☐ | **4. Games** with rules, chance, stages and hidden information | Every game in `behaviorgrad/programs/` wins at least 95% at the practised size. Say where a hint is needed, and how many simulated moves it takes | Appears met, not confirmed with 10 trainings each |
| ☐ | **5. Clear report** | For 20 programs we can't convert, the report names the line and what to write instead, before training. No false alarms on the 14 versions. `bg.teach` never switches to a weaker method without saying so | Partly built, not tested this way. It stops none of the 14 versions |
| ☐ | **6. Better than results alone** | Compared with `guide="true"`, which sees only the final results, same seeds, for every program in items 1 and 3. **(1)** Same 50 runs: at most a tenth of its error. Where it reaches 0.05 or better, ours is no worse. **(2)** 100 times fewer runs: ours with 50 runs has the smaller error even if it gets 5,000, for 13 of the 14 versions. State that our student is told the list of steps and the baseline isn't, and the computing time of both | **Met for the 14 versions of item 1:** (1) 14 of 14, (2) 13 of 14. The tax misses (2), matrices just meets it with 9 of 10 trainings. With the student since item 2b (2) is met by 14 of 14 ([results](research/results-alone.md#results), [commit](https://github.com/Glavin001/PlayGrad/commit/d081a2d)). The programs of item 3 are missing, so it is not ticked |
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

**Order:** 1 and 2 together, then 2b (done), 2c, 3, 5, 6, 7. Confirm 4 along the way.

## Later milestones

These are proposals. None starts without the owner's approval. The acceptance criteria are written and agreed before the work starts.

- **Milestone 2, more kinds of programs:** numbers far outside the practised range; places that depend on the inputs; `x % y` with a changing `y`; calculations with hidden choices; tasks with many right answers, such as the path past a rock, without showing a known way.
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
- **2026-12-29** Items 1 and 2 are ticked. 14 of 14 versions and 13 of 13 larger sizes pass, each in 10 of 10 trainings. No threshold was changed. The ten existing programs still pass. The errors of `route` and of the tax are higher than before, but within the mark ([what got worse](research/natural.md#results)).
- **2026-12-29** For item 2 the student is now told the fixed numbers in a formula. On the shortest way it no longer has to find `(j - i) ** .8` for roads longer than any it practised. This makes item 2 easier than in its first protocol. It was written down before the ten trainings ran.
- **2026-12-30** Item 1: functions that stand beside the rule are followed too, also with several `return`s. None of the 14 versions has one, so this gap did not show in the measurement ([details](research/natural.md#functions-beside-the-rule-added-after-the-measurement)). `income_tax` was measured again because of it and passes.
- **2026-12-30** Item 6, agreed with the owner before measuring: where results alone reach 0.05 or better, ours only has to be no worse. This closes the open question from 2026-12-29. New second mark: ours with 50 runs has to beat results alone with 5,000 runs, for 13 of the 14 versions. Computing time is reported without a mark.
- **2026-12-30** Item 6 comes before items 3 and 5, because the owner asked for this proof now. It is measured for the 14 versions first and can only be ticked once the programs of item 3 pass as well. Open: what the second mark asks of the programs of items 3 and 7.
- **2026-12-30** Item 6 measured for the 14 versions: both marks are met. With the same 50 runs the average error of results alone is 90 to 1,500 times as large, on the tax 5 times. With 5,000 runs results alone still lose on 13 of 14 and win on the tax. Ours takes more computing time than results alone with default settings.
- **2026-12-30** Item 6, asked for by the owner: is it the gradient that makes our student better, or only the structure? Every signal is switched off once, with everything else the same ([protocol](research/what-helps.md)). This has no pass mark and ticks nothing.
- **2026-12-30** Item 2 is met as written, but 1.5 times the size hides a weakness. In a trial with one training each, the students that pass there have errors of 0.01 to 37 at 5 times the size. Two causes: some places are learned only approximately, and the student calculates wrongly with numbers larger than it practised. The comparison of signals now also asks at 3, 5 and 10 times the size ([details](research/what-helps.md#protocol-written-before-the-runs)). Open: does the MVP need a pass mark for much longer inputs?
- **2026-12-30** Much longer inputs, asked for by the owner: practise at most 5 digits, then add numbers with 10 to 100. Trial with 2 trainings: `bg.teach` as it is gets every digit right at 10 and 20 digits in all 400 problems, 4% to 16% at 30, none at 50. Without the gradient the results are the same. [The trial of 29 December](research/language-models.md#the-trial) gets 100 digits right after 3, but is not part of the library and does not use the gradient. For decimal numbers at 5 times the size, the gradient made no clear difference either (4 programs, 2 trainings each). Not agreed yet: a roadmap item for this and its pass marks.
- **2026-12-30** New item 2b, agreed with the owner before building: much longer inputs, before item 3. It takes "exact answers at larger sizes built into `bg.teach`" out of milestone 2. Without the gradient there is no pass mark, only a comparison.
- **2026-12-30** Item 2b is built. For each part of the student, `bg.teach` now looks for a simple rule that gets every lesson right, and trains networks only for what is left over. In 12 of the 13 versions and in addition nothing is left over, so nothing is trained there. While building, addition with 20 digits is always right and the 12 versions have errors below 0.00001 at 5 times the size, **also without the gradient**. The gradient made a difference in two places: on the matrices (0.003 to 0.008 instead of 0.36 to 0.47), and when a student sees a single example. The older studies keep the student with networks only (`simple=False`).
- **2026-12-30** Item 2b is measured once with the seeds set in advance, and ticked. No threshold was changed. Items 1 and 2 were measured again with the new student: all 25 programs meet both marks in 10 of 10 trainings, none got worse ([numbers](research/natural.md#results)).
- **2026-12-30** The comparison of signals is finished, with the student as it was before item 2b ([results](research/what-helps.md#results)). At the size taught the gradient helps on all 7 calculations: without it the error is 1.8 to 3.9 times as high, and on matching 3 of 10 trainings fail. Seeing which numbers were read helps much more. At 5 and 10 times the size the gradient did not help that student at all. With the new one it decides on the matrices.
- **2026-12-30** New item 2c, approved by the owner, before item 3. Its first version asked whether a student with gradients learns formulas with up to 100 unknown weights from at most 10 runs and stays right at 100 times the length.
- **2026-12-30** **The owner replaced the experiment of item 2c with a sharper one**, before anything was measured. Building showed that the first version mostly confirms a count (106 lessons without the gradient against 5 with it), that an exact formula holds at every length however it was found, that finer steps do the same job, and that hardly any network learning is tested. New question: does the gradient let the same network learn a simulator step from far fewer runs? What was seen of the first version stays as a [small check](research/one-block.md#the-first-version-as-a-small-check).
- **2026-12-30** The new item 2c is built, not measured. New in the library: `bg.outside` records a function from outside as one step with its gradient, an option may read up to 128 numbers instead of 12, `steps.teach` has `simple="inside"`, `slope_weight=` and `tell=False`, and the search for simple rules also finds products of two numbers and a formula for each place in the code. The rules found for the 25 existing programs stay the same with the gradient. Without it, three of them get another formula that is just as right in every lesson. The owner has to confirm the marks before any student is asked at 10 times the length.
- **2026-12-31** Asked for by the owner: an [overview](overview.md) for a researcher who is new to this, and the [raw results](research/data) of the studies behind items 1, 2, 2b, 2c and 6 and of most older ones. No result, mark or status changed. Item 2c still waits for its marks to be confirmed. In the table above, the row of item 2b was missing the line between its marks and its status.
