# Can a student handle a sort of move it never met?

In [the composition study](composition.md) practising mixtures helped with new mixtures, but nothing helped with a new sort of move except practising that very sort. There are two possible reasons.

1. **Too few sorts.** With four families there is not enough variety to learn what moves have in common.
2. **Not enough said.** The student reads what an option would do right now. A swap of 5 and 2 and a trade of 3 for 3 look the same. They only differ in what they will do later, and nobody tells the student. No practice can make up for that.

The language can derive what is missing: how the result of an option turns with each quantity, as slopes to both sides. A trade says 1 for the quantity itself and 0 for others. A swap says the reverse. Doubling says 2, setting to a fixed amount says 0. `Reader.turns` gives this for any program, without the author.

The question, arms and rules were written and committed before the runs. Results follow at the end.

## Programs

Three or four quantities, two to four **base moves** (trade, more, less, pour) and **one move of a special sort, which is needed** to win, or to win in as few moves. There are twenty such sorts: swap, halve, double, sum, minus, gap, larger, smaller, mirror, clear, fill, copy, turn, rest, pair, clock, split, merge, all, equal. [They are all in one place](../../reports/behaviorgrad/kinds.py). The other rules are those of the earlier studies: at least 4 moves, at most 200 states, thoughtless habits win at most 20%, no test program in training.

## Arms

Every student trains on 512 programs and is judged at every option, with 6,400 updates and rate .003, both from the earlier studies. No tuning. Four sorts are left out for the test. Five seeds go once through all twenty sorts, ten seeds twice.

| Arm | Its 512 programs |
|---|---|
| no other sorts | 512 with base moves only |
| 4 other sorts | 256 with base moves, 64 for each of 4 sorts |
| 16 other sorts | 256 with base moves, 16 for each of 16 sorts |
| the same sorts | 256 with base moves, 64 for each of the 4 tested sorts: what practice can reach |

Each arm once with a student that reads what options do **now**, and once with one that also reads how they **turn**. 80 students in all.

## Measure and rules

Share of 160 test programs won, 40 for each of the 4 left-out sorts, within twice the fewest moves. Paired 95% intervals over 10 seeds have to exclude zero.

- **Variety of moves teaches to handle new ones** if 16 other sorts beat none. It is the variety, not only the presence of others, if 16 beat 4.
- **The description was what was missing** if "turns" beats "now" with 16 other sorts.
- **The problem is solved** only if 16 other sorts come within 5 points of the same sorts. Otherwise the gap is reported.

Adding numbers to the description also makes the student a little bigger. If "turns" helps, that may be part of it. The arm without other sorts shows how much "turns" helps when there was nothing to learn it from.
