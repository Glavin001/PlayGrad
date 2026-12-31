# Raw results

One line of JSON for each training. The scripts in [`reports/behaviorgrad`](../../../reports/behaviorgrad) turn them into the tables of the studies, so every number can be checked without training anything.

From the repository root, with `D=docs/research/data`, `R=reports/behaviorgrad` and `export JAX_PLATFORMS=cpu PYTHONPATH=.`:

| File | Trainings | Study | Table |
|---|---:|---|---|
| `natural-before.jsonl`, the library before items 1 and 2 (2b56fc8) | 250 | [natural](../natural.md) | `python $R/natural.py show $D/natural-before.jsonl` |
| `natural-networks.jsonl`, items 1 and 2 with networks only (e409690) | 250 | [natural](../natural.md) | `python $R/natural.py show $D/natural-networks.jsonl` |
| `natural-income-tax.jsonl`, one program again (811133e) | 10 | [natural](../natural.md) | `python $R/natural.py show $D/natural-income-tax.jsonl` |
| `natural-rules.jsonl`, with simple rules before networks (8bf0ed9) | 250 | [natural](../natural.md) | `python $R/natural.py show $D/natural-rules.jsonl` |
| `results-alone.jsonl` (d081a2d) | 210 | [results alone](../results-alone.md) | `python $R/alone.py show $D/natural-networks.jsonl $D/results-alone.jsonl` |
| `what-helps.jsonl`, one signal switched off at a time | 560 | [what helps](../what-helps.md) | `python $R/what_helps.py show $D/what-helps.jsonl` |
| `longer-inputs.jsonl` (8bf0ed9) | 310 | [longer inputs](../longer-inputs.md) | `python $R/longer.py show $D/longer-inputs.jsonl` |
| `one-block-building.jsonl`. **Seen while building, not the measurement** | 208 | [one block](../one-block.md) | `python $R/one_block.py show $D/one-block-building.jsonl` |
| `one-block-tuning.jsonl`, 6 settings for each student | 144 | [one block](../one-block.md) | |
| `steps.jsonl` (d52c405) | 1,440 | [steps](../steps.md) | `python $R/steps.py table $D/steps.jsonl` |
| `gradient-games.jsonl`, `Adder` and `JustGo` | 80 | [gradient](../gradient.md) | `python $R/gradients.py table $D/gradient-games.jsonl` |
| `gradient-books.jsonl` | 40 | [gradient](../gradient.md) | `python $R/gradients.py table $D/gradient-books.jsonl` |
| `gradient-calculations.jsonl`, 144 lines with several trainings each | | [gradient](../gradient.md) | `python $R/gradients.py rules-table $D/gradient-calculations.jsonl` |
| `many-programs.jsonl` | 40 | [many programs](../many-programs.md) | `python $R/many.py --table $D/many-programs.jsonl` |
| `many-programs-gpu.jsonl`, the same again without the arm "win", and `many-programs-longer.jsonl` | 32, 16 | [many programs](../many-programs.md) | |
| `composition.jsonl` | 32 | [composition](../composition.md) | `python $R/together.py --table $D/composition.jsonl` |
| `new-moves.jsonl`, first round | 80 | [new moves](../new-moves.md) | `python $R/kinds.py --table $D/new-moves.jsonl` |
| `new-moves-more-programs.jsonl`, second and third round | 50 | [new moves](../new-moves.md) | `python $R/kinds.py --table $D/new-moves-more-programs.jsonl` |
| `recipes.jsonl`, `recipes-second.jsonl` | 447, 192 | [BehaviorGrad, part 1](../behaviorgrad.md) | `python $R/recipes.py --table $D/recipes.jsonl` |
| `freedom.jsonl`. The runs of the second student, which attends, were never finished | 60 | [BehaviorGrad, part 2](../behaviorgrad.md) | `python $R/freedom.py --table $D/freedom.jsonl` |
| `guides.jsonl` | 90 | [BehaviorGrad, part 3](../behaviorgrad.md) | `python $R/guides.py --table $D/guides.jsonl` |

**Names in the files.** `small` and `large` are the errors at the size taught and on larger inputs. `error` in the one-block files is a pair for each length: over the whole path, and at its end. `who`, `how` and `arm` name the student.

**Not here:** the raw results of the three first worlds, of the single building blocks and of the programs made of two blocks in [gradient](../gradient.md), and of the exact trials in [language models](../language-models.md). Their tables are in the documents, and their scripts are in the repository. Trained networks are not here either. The settings that were tried before the older studies are described in them, without raw results.
