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

## Results

80 students, 10 per arm, on one GPU in 171 seconds.

| It reads | Besides base moves it trained on | Its own programs | New programs, base moves | A new sort of move |
|---|---|---:|---:|---:|
| now | no other sorts | 99.3 | 66.8 | 40.0 |
| now | 4 other sorts | 98.8 | 64.0 | 38.9 |
| now | 16 other sorts | 99.1 | 66.7 | **41.7** |
| now | the same sorts | 99.2 | 63.8 | 49.0 |
| turns | no other sorts | 99.6 | 66.8 | 31.9 |
| turns | 4 other sorts | 99.6 | 62.0 | 33.9 |
| turns | 16 other sorts | 99.6 | 63.7 | 37.0 |
| turns | the same sorts | 99.1 | 62.5 | 46.4 |

| On a new sort of move | Points (paired 95% interval) |
|---|---|
| now: 16 other sorts against none | +1.7 (-2.0 to +5.3) |
| now: 16 against 4 | +2.8 (-0.2 to +5.9) |
| now: still missing against the same sorts | +7.3 (+2.9 to +11.7) |
| turns: 16 other sorts against none | +5.1 (+2.1 to +8.1) |
| turns: 16 against 4 | +3.0 (-1.0 to +7.1) |
| turns: still missing against the same sorts | +9.5 (+5.1 to +13.8) |
| **turns against now, 16 other sorts** | **-4.8** (-8.9 to -0.6) |
| turns against now, no other sorts | -8.2 (-12.8 to -3.5) |

- **Adding the turns made students worse,** with 512 programs. By the rule above, "the description was what was missing" is not shown. See the correction below for what this does not say.
- **Variety of moves:** not shown for students that read what options do now. Shown for those that read the turns (+5.1), but they end up lower all the same.
- **Not solved.** 7 points are missing to what practice with the very sorts reaches.

What stands out was not part of the question. Every student wins about 99% of its own programs and about 65% of new ones, also with nothing but familiar moves. It knows its 512 programs by heart. Then more numbers to read are more to learn by heart. Moments which look exactly alike hardly exist in the data (2 of 98,496).

**Correction.** An earlier version of this page concluded from those last two points that missing information does not matter. That does not follow.

- Moments that never repeat can be learnt by heart one by one. In a new program the same description can still leave the answer open, as with the swap and the trade. The count says something about this data, not about the task.
- The turns are not what a move means. They are measured by running it with one more and one less. The values are exact, but how a move behaves further away is left to guess. The language knows the rule itself: "a becomes b", "b becomes b + min(a, 9 - b)". No student has read that yet.

## Second round: more programs

Written after the results above and before any run of this round.

Programs cost next to nothing, they are written by chance and solved in a fraction of a second. So: **does a student that cannot learn its programs by heart handle a new sort of move? And does saying more pay off then?**

- **Arms:** 512, 2,048 and 8,192 programs. Half with base moves, half with 16 other sorts in equal parts. Each reading what options do now, and reading also how they turn.
- **Training:** 25,600 updates for every arm, four times as many as before, because 8,192 programs cannot be learnt in 6,400. Everything else stays, also the test programs and the ten seeds with their left-out sorts.
- **More programs help with a new sort of move** if 8,192 beat 512, with a paired 95% interval above zero. For each way of reading.
- **Saying more pays off with enough programs** if "turns" beats "now" at 8,192 in the same way.

**Changed before any run of this round:** the students that read turns are dropped, and the last rule with them. Turns are a measurement around a point, not the meaning of a move, so they are not worth more computing. A study in which students read the rules themselves takes their place and gets its own protocol.

**Also before any run:** training is faster now, with half precision inside. The first round, done again, gave [the same results](speed.md). All arms of this round use it, so they are compared with each other and not with the first round.

### Results of the second round

30 students, 10 per arm, 25,600 updates each, in 148 seconds on one GPU.

| Programs | Its own programs | New programs, base moves | A new sort of move |
|---:|---:|---:|---:|
| 512 | 100.0 | 67.0 | 44.3 |
| 2,048 | 94.9 | 73.2 | 50.3 |
| 8,192 | 74.8 | **82.0** | **56.0** |

| More programs | New programs, base moves | A new sort of move |
|---|---|---|
| 2,048 against 512 | +6.2 (+2.2 to +10.2) | +6.0 (+2.5 to +9.6) |
| 8,192 against 2,048 | +8.8 (+6.5 to +11.1) | +5.6 (+2.6 to +8.6) |
| 8,192 against 512 | +15.0 (+11.6 to +18.4) | **+11.6** (+8.1 to +15.2) |

- **More programs help with a new sort of move:** yes, by the rule above. Both steps help, and the second one as much as the first.
- **Learning by heart was in the way.** With 512 programs a student wins all of its own and 67% of new ones. With 8,192 it no longer knows its own by heart, and is better at everything new.
- **It is not at its end.** With 8,192 programs the students win only 75% of what they train on. More training or a larger network may help. That was not tested.
- **Not shown:** whether new sorts of moves catch up with practised ones. The gap to familiar moves is still 26 points, though the two groups of test programs are not equally hard.

## Third round: what holds them back?

Written after the results above and before any run of this round.

With 8,192 programs the students win 75% of what they train on. **Is that too little training, or too small a network?** It matters for the next study: what a student gains from reading the rules cannot show if it has no time or room to use it.

- **Two new arms,** each with one change to the students with 8,192 programs: four times the updates (102,400), or twice the width (96 instead of 48 numbers, about four times the parameters). Same programs, same ten seeds, rate .003 without tuning. The 8,192 arm of the second round is what they are compared with.
- **Training was too short** if the first arm wins more with a new sort of move, with a paired 95% interval above zero. **The network was too small** if the second does.
- The same comparison for new programs with base moves and for its own programs is reported, but decides nothing.
- A wider network may need another rate. If it does not help, that is not ruled out as the reason.

### Results of the third round

20 students, 374 seconds on one GPU. Compared with the students of the second round with 8,192 programs, paired 95% intervals.

| | Its own programs | New programs, base moves | A new sort of move |
|---|---|---|---|
| 25,600 updates, width 48 | 74.8 | 82.0 | 56.0 |
| four times the updates | 85.5: +10.7 (+10.3 to +11.0) | 81.0: -1.0 (-4.1 to +2.1) | 56.2: **+0.2** (-1.8 to +2.3) |
| twice the width | 76.0: +1.2 (+0.7 to +1.7) | 79.4: -2.6 (-5.5 to +0.3) | 56.6: **+0.7** (-0.8 to +2.2) |

**Neither helps with a new sort of move,** by the rule above. More training only makes the students better at the programs they train on. More programs did help, so within these limits it is what they see that counts, not how long or with how large a network. The wider network was not tuned.
