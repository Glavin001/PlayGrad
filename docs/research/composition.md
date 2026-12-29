# A new mixture of known moves, or a new move: which one is hard?

In [the first study of many programs](many-programs.md) a student won 44% of new programs of known families and 13% of a new family. A new family has new basic moves and a new way to combine them, both at once. This study takes the two apart.

The question, arms and rules were written and committed before the runs. Results follow at the end.

## Programs

- **Known families.** The four of the first study: resources, jugs, switches, registers.
- **Mixtures.** Moves of two families act on the same things, for example trades that need a lamp to be on, or a sum on what was poured. Six pairs.
- **A new move.** A program of a known family with one more option of a sort no family has: swap two amounts, or halve one. Jug programs with a new move have two jugs, because three jugs and one more move are more options than the student can read.

**Every part is needed.** Without the moves of either family, or without the new move, the goal is out of reach or needs more moves. All other rules are those of the first study: at least 4 moves, at most 200 states, thoughtless habits win at most 20%, no test program in training.

Test sets: 100 programs per known family, 40 per pair, 40 per family with a new move.

## Arms

Every student trains on about 512 programs, judged at every option, with 1,600 updates and rate .003, the best rate of the first study. No further tuning.

| Arm | 256 programs | The other 256 |
|---|---|---|
| apart | known families | known families |
| some mixed | known families | three of the six pairs |
| all mixed | known families | all six pairs |
| new move | known families | known families with a new move |

Mixtures are always tested on the three pairs that "some mixed" did not train on. Each of the three-pair sets contains all four families. The next seed gets the other three pairs. Seeds 0 to 7.

"All mixed" and "new move" show what is reachable with practice. Mixtures may simply be harder than programs with a new move, so the raw scores of "apart" must not be compared with each other.

## What would count

All with paired 95% intervals over the 8 seeds that exclude zero.

- **Combining is an obstacle** if "all mixed" beats "apart" on the mixtures.
- **A new move is an obstacle** if "new move" beats "apart" on programs with a new move.
- **Which one is bigger:** the share of the reachable score that "apart" keeps, on mixtures minus on new moves. Above zero: a new move costs more. Below: combining costs more.
- **Combining can be learnt in general** if "some mixed" beats "apart" on pairs it never saw.

One limit is known beforehand. The student reads what each option would do right now, also for a new move. What it has to foresee is what the option will do later.
