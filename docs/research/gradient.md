# Does the gradient of winning teach better than rewards and best moves?

The gradient of a move is the win value if this move is made now, minus the win value of the state. The win value is the average of 0.97 ^ (moves until the win) for the student as it plays now. [`behaviorgrad/gradient.py`](../../behaviorgrad/gradient.py) calculates it exactly from the program.

Everything here is made by [`reports/behaviorgrad/gradients.py`](../../reports/behaviorgrad/gradients.py).

## First comparison: three small worlds

### Protocol, written before the runs

| World | What it tests | States |
|---|---|---:|
| `MakeTool` | A tool from raw material, where a wrong move loses the game | 106 |
| `Deliver` | A reward machine with three stages and chance | 24 |
| `Doors` | The student sees less than the solver: it has to read a note before it chooses | 24 |

| Student | Learns from |
|---|---|
| PPO | Its own games and a reward of 1 for winning, with 0.97 per move |
| Best moves | What `bg.teach` teaches by default: all best moves of a perfect player, and which moves are allowed |
| Gradient | `bg.teach(..., guide="gradient")`: 8 updates for each gradient, with a step of the same size in every state |
| Plain gradient | The bare derivative of the win value, 1 update for each gradient |

- **Same for all:** the network (two layers of 64), Adam, the limit of 100 moves per game, and the 1,000 test games. PPO has a second network of the same size for its value estimate.
- **Settings:** learning rates 0.001, 0.003 and 0.01, for PPO also 8 or 64 games per batch. Each world and student gets the setting with the best median on seeds 100 to 102. The results come from seeds 10 to 19.
- **Done:** 95% of the 1,000 test games won, in two tests in a row. A run ends at the latest after 1,000,000 simulated moves or 20,000 updates.
- **Counted:** every simulated move of the program, including those for listing its states. Test games are not counted, for nobody.
- **Better** means better in at least 9 of the 10 runs with the same seed.

**The work stops here and the result is shown if** the gradient does not need fewer simulated moves than PPO in all three worlds, or does not win more games than best moves in `Doors`.

**Changed since the plan, before these runs.** On `Adder` the student had 79% of the best possible win value after 2,000 updates and 90% after 8,680, and hardly improved any more. The gradient was right, but the step was not: it multiplies the odds, and where the student was sure of a wrong answer the right one had odds of almost 0. Odds below 0.1% now count as 0.1% when the target is calculated, and the learning rate of `bg.teach` with the gradient is 0.01 and not 0.003. This was chosen on seeds 0 to 4 of five worlds, including the three above.
