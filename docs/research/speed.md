# How fast is it, and where does the time go?

Measured on one A100 with 40 GB, 40 students at once, the programs of the [new moves study](new-moves.md).

## Training

| Change | Per update and student | |
|---|---:|---|
| before | 140 µs | |
| draw all rows of a round at once | 129 µs | the same students, bit for bit |
| one call to the optimizer | no gain | not kept |
| half precision alone | 125 µs | not worth it alone |
| messages not stored | 116 µs | the same gradient |
| messages not stored **and** half precision inside | **84 µs** | gradient differs by 1% |
| faster but rougher multiplication (TF32) | no gain | not kept |
| groups of 16 instead of 40 students | 118 µs | slower |
| without the Triton compiler | 96 µs | slower |

**What limits it is moving numbers, not computing.** The network is small: 48 numbers per quantity and option. So the card reads and writes far more than it multiplies. A profile showed 45% of the time on one large array, the messages between every option and every quantity, which was written and read back in each of six rounds. It is no longer stored. Every sum works it out again, which is cheaper than fetching it.

**A whole study** of 40 students with 6,400 updates went from 72 to 67 seconds the first time, and to **27 seconds** when it was compiled before. Compiling takes about 40 seconds, longer than the training. `JAX_COMPILATION_CACHE_DIR` keeps the result.

**Do the students still learn the same?** The 40 students of the recorded study again, same seeds:

| Programs won | Before | Now | Difference (paired 95% interval) |
|---|---:|---:|---:|
| its own | 99.1 | 99.1 | +0.0 (-0.2 to +0.2) |
| new, base moves | 65.3 | 64.3 | -1.0 (-2.6 to +0.6) |
| new sort of move | 42.4 | 42.1 | -0.3 (-1.8 to +1.2) |

No difference is shown. One of up to 2.6 points is not ruled out.

## Making and solving programs

The solver ran the author's Python in every state of every program. [`bulk.py`](../../behaviorgrad/bulk.py) runs it once per program, on symbols, and gets the rules as lines of one common code. One compiled machine then runs the lines of thousands of programs at once.

| For each program that is tried | Before | Now |
|---|---:|---:|
| understand the rules, one processor core | 0.2 ms | 0.7 ms |
| solve | 3.2 ms | 0.2 ms on the GPU, 1.5 ms on 4 cores |

The results are the same: 8,061 states of 420 programs compared one by one, and seven files of programs made again bit for bit.

**What is left:** understanding the rules is Python, and now takes most of the time. It runs on as many cores as there are, but not on a GPU. Without a GPU the new way is not faster overall.
