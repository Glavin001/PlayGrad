# Does the report say what it can't convert?

Item 5 of the [roadmap](../roadmap.md): for 20 programs that can't be converted into steps, `bg.report` has to name the line and say what to write instead, before any training. This page holds the test set and what happens today. **The report itself was not changed.**

Measured on 2026-12-29 with `behaviorgrad/` as in commit `2b56fc8`, before items 1 and 2 of the roadmap. The programs, the exact lines, the reasons and the convertible versions are in [`reports/behaviorgrad/unconvertible.py`](../../reports/behaviorgrad/unconvertible.py).

```
export JAX_PLATFORMS=cpu PYTHONPATH=.
python reports/behaviorgrad/unconvertible.py list                # every program with its line, the reason and what to write
python reports/behaviorgrad/unconvertible.py check               # about 1 minute on 4 cores
python reports/behaviorgrad/unconvertible.py today OUT.jsonl     # about 15 minutes on 4 cores
```

## Result

| | Of 20 |
|---|---:|
| `bg.report` names the right line | **5** |
| and also says what to write instead, in a way that fits | **2** (`loan`, `shop`) |
| `bg.report` gives a general hint without any line | 10 |
| `bg.report` finds nothing wrong | 1 (`travel`) |
| `bg.report` stops with an error in place of a report | 16 |
| `bg.teach` stops with an error before training | 17 |
| `bg.teach` trains with a weaker method | 3 |
| and says that it switched | **0** of these 3 |

**The most common gap:** 10 programs get the same sentence, "more than 512 ways through this code. Shorten its loops, or use bg.where, bg.min and bg.max, which do not branch". It names no line. The programs have ten different causes, from `break` to `sorted` to a library function.

## Today, program by program

How it was judged, fixed before measuring except where noted:

- **Right line:** the text of the report or of its error names the line that can't be converted. For a `break`, `return`, `append` or `pop`, the `if` or `while` around it also counts, and for the `try` its other lines. For `shipment`, the `if`s of the helper function count too.
- **Says what to write:** the text names a replacement that fits this program. This was judged by hand, after seeing the messages. A general hint without a line is shown as "general".
- **Error:** as in the roadmap, from one training with 50 runs. A constant answer gets about 0.8.

| | Program | Line that can't be converted | Right line? | Says what to write? | What `bg.teach` does |
|---:|---|---|---|---|---|
| 1 | `loan` | `while debt > 0:` | **yes** | **yes**, a `while` with a limit | stops, same message |
| 2 | `bakery` | `break` | no | general | stops, same message |
| 3 | `paid_twice` | `return amounts[later]` | **yes**, the `if` above it | no | weaker method, error 0.98 |
| 4 | `taxi` | `fare = ZONES[int(km / 5)]` | **yes** | wrong: "Use bg.sin, bg.sqrt, ... in place of math" | stops, same message |
| 5 | `election` | `counts[vote] += 1` | no | general | stops, same message |
| 6 | `hike` | `good.append(h)` | no | general | stops, same message |
| 7 | `poster` | `start, low = rising.pop()` | no | general | stops, same message |
| 8 | `room` | `taken[s:s + h] = [1] * h` | no | no: "[1] is not a number" | stops, same message |
| 9 | `middle` | `return sorted(times)[3]` | no | general | stops, same message |
| 10 | `hot_days` | `return sum(1 for d in degrees if d > average)` | no | general | stops, same message |
| 11 | `alarms` | `if any(heat[hour, machine] > 80 for machine in range(3)):` | no | general | stops, same message |
| 12 | `shipment` | `return sum(postage(kg) for kg in parcels)`, a function outside of the rule | no | general | stops, same message |
| 13 | `shop` | `best = min(range(6), key=lambda i: price[i] + 2 * km[i])` | **yes** | **yes**, `bg.where` or a `bg.table` | weaker method, error 0.74 |
| 14 | `workers` | `heapq.heapreplace(free, free[0] + job)` | no | general | stops, same message |
| 15 | `eggs` | `return eggs % box` | **yes** | no | weaker method, error 1.07 |
| 16 | `travel` | the choice after the `*` in `def travel(…, *, by: bg.Choice(…))` | no, reports no problem | no | stops: "Write a rule that sets them" |
| 17 | `check_digit` | `return sum(int(digit) for digit in str(member)) % 10` | no | no: "invalid literal for int() with base 10: 'a'" | stops, same message |
| 18 | `throws` | `return len(set(dice))` | no | no: "unhashable type: 'Num'" | stops, same message |
| 19 | `average_order` | `return sales / orders` inside of a `try` | no | no: "plain Python gives 0, compiled inf. Please report this rule" | stops, same message |
| 20 | `savings` | `for _ in range(long):` | no | general | stops, same message |

Details that the table leaves out:

- **The 3 silent switches** (`paid_twice`, `shop`, `eggs`): the result ends with "taught by results and the gradient". It does not say that steps were tried first, why they failed, or that this is the weaker method. There is no warning. The report did name the line in all three, but only if the author asks for it.
- **`paid_twice` is named with a reason that doesn't help:** "which number it reads follows no straight-line formula of step and option for 64% of them". The real reason is that the `return` ends the loops early.
- **`loan`:** following the message works. With `while debt > 0 and months < 12` the rule can be converted today.
- **`shop`:** the message is about the comparison inside of `min`. It never says that the number of a shop is used as a place in the next line.
- **`room`, `check_digit` and `throws`:** Python's own traceback passes through the right line, but the message does not name it.

## How the set was made

- Every program is a small task of its own, and each has a different kind of line. The starting point was the list in the task for this work. Added beyond it: an input as the number of rounds in `range`, `min` with a `key`, a library function (`heapq`) and an error caught with `try`.
- Left out on purpose: a place that depends on a value in the code, as in the knapsack. That is item 3.
- No program could be converted on `main`, so none was replaced for that reason. **Two were replaced anyway,** because the line named for them was not what stood in the way:
  - A rain tank with `return day` in a loop. With `bg.max` in place of `max` it can be converted today, since a single early `return` in a short loop gives only 11 ways through the code. Now `paid_twice`.
  - One savings account over up to 12 years. With `bg.max` in place of `max`, only a formula with 13 numbers stood in the way, not `range(years)`. Now three accounts.
  - `bakery` was one queue of ten orders at first. It is now four days, so that the `break` counts by itself.
- **To find such cases,** eight programs that also hold `max`, `if` or overwritten names come in a third version, in which all of that is already written in today's notation and only the named line is left. It has to be refused too. `check` tests this. The other programs hold nothing else that stands in the way.

## What was checked

- **Same results:** both versions of all 20 programs agree on 1,000 random inputs and 2,000 inputs made of ends, middles and round numbers, where ties and borders are common. Tolerance: one part in a billion. For `travel`, the second version is compared with the cheapest of the three choices, because the original leaves the choice open.
- **The second versions can be converted today:** nothing stands in the way of any of them, and `bg.teach` works in steps for all 20.
- **They are not all learned well.** This was not asked for here. One training each with 50 runs: 16 of 20 have an error of at most 0.02. The others are `travel` 0.026, `taxi` 0.11, `check_digit` 0.12 and `eggs` 0.99. So "take away 128 boxes if they fit, then 64, 32, …" can be converted, but a student does not learn it. The report should not promise that it does.

## Found along the way, not fixed

`bg.report` stops on every rule with **whole-number inputs that are named with `over=`** and run into a comparison. The convertible version of `bakery` is one: "bakery_steps has no input 'orders[0]'". `bg.teach` works on it. The smallest example:

```python
@bg.rule
def f(x: bg.Many(bg.Count(0, 9), over=[(0, 0), (0, 1)])):
    return bg.where(x[0, 0] > 4, 1, 0) + x[0, 1]

bg.report(f)      # TypeError: f has no input 'x[0]'
```

`Rule.why` in `calculation.py` asks for `x[0]`, while `_wrap` in `rivals.py` calls the same number `x[0,0]`. With `bg.Real`, or without `over=`, the report works. Until this is fixed, it is a false alarm.

## Not checked

- What the report says after items 1 and 2. The change to the framework was not published when this was measured. Some of the 20 may then be convertible. `shipment` is the likeliest, if functions outside of the rule are followed as well. `check` or `today` shows it. Such a program no longer fits the test and would need a replacement.
- False alarms on the 14 natural versions of item 1. They are on the branch `claude/natural-python`, not in `main`, and were not run here.
- More than one training for each program. The errors above say which method was used, not how good it is on average.
