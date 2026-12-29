# What language models get wrong, and whether our lessons can teach it exactly

**Short answer:** a student that works in steps learned all seven tasks below exactly, also far beyond the size it was taught in. For each size this can be proven in seconds, without trying a single problem. **This student is not a language model.** Whether a language model can be taught the same way has not been tried.

## What the papers find

| What goes wrong | Paper | What was measured |
|---|---|---|
| **Following a chain in the head.** A was born in the same year as B, B in the same year as C | [Physics of Language Models, part 4.1](https://arxiv.org/abs/2512.17351) | Models of the usual size, trained on 100 billion tokens, fail at 2 links, in texts of 100 tokens |
| **Calculating with facts that were learned.** Was A born before B? Who was born on this day? | [Part 3.2](https://arxiv.org/abs/2309.14402) | Comparing among 100 options without writing down the way there: close to guessing. Finding a person from a fact: close to 0% |
| **Multiplying** | [Why can't transformers learn multiplication?](https://arxiv.org/abs/2510.00184) | 4 × 4 digits: below 1% if taught only by results. 100% if the steps were shown at first. 99% if the model also had to say the running sum |
| **Following a long procedure**, although every step is easy | [When LLMs stop following steps](https://arxiv.org/abs/2605.00817) | 61% right with 5 steps, 20% with 95. Wrong or swapped numbers and skipped steps grow from 22.5% to 36.3% of the first mistakes |
| **Running a machine from its table** | [The illusion of procedural reasoning](https://arxiv.org/abs/2511.14777) | It is harder to find the right row among 40 than to remember one of 40 states |
| **Longer inputs than in training** | [Your context is not an array](https://arxiv.org/abs/2408.05506) | The cause for parity: models cannot reach "number i" in their text. They can find something by its name |

**These have one thing in common:** the single calculation is rarely the problem. The model reads the wrong number, or does not know which step it is on. "Which numbers did this step read?" is also what helped most [in our own study](steps.md#results).

**What already works in papers:** networks with [perfect results on graphs 100 times larger](https://arxiv.org/abs/2402.11628), taught by the steps of the algorithm. [Proofs that a learned program is always right](https://arxiv.org/abs/1704.06611), by checking a small set of cases. [Logic formulas of any depth](https://arxiv.org/abs/2608.31067), learned from depth 1 and 2. They were built for their tasks, or their steps were written by hand. Addition in language models gets to [99% with 100 digits after training with 20](https://arxiv.org/abs/2405.17399), with a special way of numbering the digits. [Training language models on the steps of Python programs](https://arxiv.org/abs/2510.02387) exists as well.

## The trial

Seven tasks of this kind, each written as an ordinary program of 5 to 20 lines in [`reports/behaviorgrad/exact.py`](../../reports/behaviorgrad/exact.py). This was tried on 29 December 2026 after the papers were read. There were no predictions, and the method was changed until it worked, on seed 0. Seeds 1 and 2 were run once at the end.

| Task | One problem | From the papers |
|---|---|---|
| Parity | Is the number of ones in 100 bits odd? | Your context is not an array |
| Addition | 100 digits + 100 digits, half of them with long chains of carries | Longer inputs |
| Multiplication | 20 digits × 20 digits, as in school | Multiplying |
| Arrows | 40 names with an arrow to another name, in any order. Where am I after 16 arrows? | Following a chain. Here the arrows are in the question |
| Machine | The table of a machine with 4 states, and 100 signs. In which states has it been? | Running a machine |
| Brackets | `([][()])`: does every bracket have its partner? | Grammars, in parts 1 and 4.1 |
| Formulas | a = 3, b = 7, c = 5, d = b · c, e = d − a … modulo 23, found by name | Following a long procedure, and mental arithmetic in part 4.1 |

**How it is taught:** 50 runs of the program in a small size, such as 3 digits, and 10 in another size, such as 2. With only one size, multiplication could not tell "3" from "the number of digits".

**`bg.teach` alone is not enough.** On the size taught it was right in all or nearly all problems of six tasks, on larger ones it broke down. The place to read is learned only approximately. In addition, "digit i of the first number" became place 1.12 · i − 0.12. That is close enough for the three digits taught, and wrong from place 6 on. Two changes make it exact:

1. **The simplest explanation counts.** Every learned part is replaced by the simplest one that gets all lessons right. For the place to read this is a whole-number formula such as "row i − 1, column i + j". Sums get one too. For products there is none, so they stay a network.
2. **Every case is checked.** A digit is 0 to 9, a carry too, and the program knows that. So one step of multiplication has at most 10 · 10 · 10 · 10 cases. The network answers all of them, and those it gets wrong become new lessons, until none is left.

Whole numbers are rounded after every step, so small errors do not add up.

**What "proven" means here:** for the size asked about, every number is read from the right place, and every case that can occur in any step has been checked. Then every step is right for every possible input. The proof relies on the ranges the program declares, and on the student being given the list of steps.

| Task | Taught | `bg.teach` alone, on that size | `bg.teach` alone, larger | With both changes, larger | Largest asked about | Right there | Proven |
|---|---|---:|---:|---:|---|---:|---|
| Parity | 6 bits | 100% | 0% (100 bits) | 100% | 300 bits, 600 steps | **100%** | yes |
| Addition | 3 digits | 100% | 0% (20 digits) | 100% | 100 digits, 400 steps | **100%** | yes |
| Multiplication | 3 × 3 digits | 96% | 0% (8 × 8 digits) | 100% | 20 × 20 digits, 1,620 steps | **100%** | yes |
| Arrows | 6 names, 3 arrows | 100% | 73% (20 names, 16 arrows) | 100% | 40 names, 16 arrows, 1,297 steps | **100%** | yes |
| Machine | 5 signs | 100% | 17% (50 signs) | 100% | 100 signs, 1,800 steps | **100%** | yes |
| Brackets | 6 brackets | 100% | 57% (12 brackets) | 100% | 20 brackets, 585 steps | **100%** | yes |
| Formulas | 3 lines | 45% | 0% (10 lines) | 100% | 16 lines, 803 steps | **100%** | yes |

- **Share of problems with every number of the answer right.** 200 new problems for each size and training, three trainings per task. All 21 trainings gave the same result with both changes: 12,600 of 12,600 problems right.
- **Time:** 18 to 184 seconds to teach and check one task on a computer with 4 processor cores, three tasks at a time. Proving one more size took at most 9 seconds.
- **Extra lessons:** five tasks needed none. Multiplication needed 4,151 to 11,738 of its 22,564 cases, formulas 1,152 of 105,729.
- **The check also says no.** Multiplication taught with 3 digits only: "8 numbers are read from the wrong place" for 8 digits, and in fact only 3 of 200 problems are right there (one training).
- **"Brackets" has a yes or no as its answer,** so 50% there is guessing.

"Right" means every number of the answer, for example all 40 digits of a product. The right answers come from a second calculation that does not use the program: Python's own numbers, or a few lines written in another way.

## What this does not show

- **A language model has to do more.** Our student is told the list of steps, has its own place for every number, and three separate parts. A language model has to find the next step in its own text, and find numbers there.
- **Most of what the student learned ended up as formulas.** Only products are still calculated by a network. That comes close to finding the program again from its steps. It is why the results are exact, and also why they say little about networks in general.
- **The program has to exist.** Someone writes it. The student learns to do what it does.
- **Facts stored in a model are not covered.** Part 3.2 is about facts from training, not from the question.
- **Everything has to be a whole number in a known range.** For real numbers there is no list of all cases.

## What a language model would need

The record already contains what the papers miss: which numbers a step reads, by name. Written as text, one step of a multiplication could look like this:

```
total[1,2] = out[0,3] + a[1] * b[2] + carry[1,2] = 4 + 7 * 3 + 2 = 27
carry[1,3] = 27 // 10 = 2
out[1,3] = 27 % 10 = 7
```

Each number is found by its name and not by its position, which is what [Your context is not an array](https://arxiv.org/abs/2408.05506) recommends. The trial to run next: a small transformer, taught with results only, with plain steps, and with steps that name what they read. Asked about the size taught and about larger ones.
