# Working in PlayGrad

This repository holds two projects. Read the page of the one you work on before you start:

- **BehaviorGrad** (`behaviorgrad/`, `docs/behaviorgrad.md`): [docs/roadmap.md](docs/roadmap.md). Its working rules are there.
- **Kinetix with NablaEngine and NablaPO** (`playgrad/`, `reference/`): [docs/findings.md](docs/findings.md). The rest of this page is about this project only.

**Before you propose or run an experiment, read [docs/findings.md](docs/findings.md).** It says what is known, how sure it is, what was tried and which earlier claims were wrong. [docs/runs.csv](docs/runs.csv) has
one row per run since the Car-Ramp study of 2026-12-28. [docs/stability-journal.md](docs/stability-journal.md) has every protocol and result in the order they happened. Do not repeat a run that is listed there without saying what the repeat adds.

## The question

Take Kinetix, use NablaEngine as the physics and NablaPO as the learner, and see whether it learns with less training than PPO. Two results, always reported apart:

1. **Does it learn?** Trained and played in the same physics.
2. **Does it carry over?** The same frozen policy in original Kinetix.

Compare NablaPO and PPO on the same physics. Do not change a level, its reward or its physics to make the method work. Practice starts along a scripted win are help: such a run never counts as solving a level. Random pushes in training are part of a setup and always named. The policy is scored without either.

## Every experiment

- **Before:** write the protocol into the journal: question, what runs, the one thing that changes, seeds, measure, what each outcome will mean, cost. Try the exact path on the CPU first.
- **After:** write the result into the journal by that rule, failures and deviations included. Then update `findings.md`, add the runs to `runs.csv` (`reference/score_saves.py`), run `scripts/level_status.py` if a level's result changed, commit and push.
- **Say exactly what was measured:** level, setup name, commit, seeds, decisions, which physics, how many saves were scored. Give counts ("two of four seeds"). "Never learned" means "not within N decisions".
- **Keep apart** what was measured, what is likely and what was not tested. A setting chosen on a seed or level is not confirmed by that seed or level.
- **When something turns out wrong,** correct it where it stands, with the date, and list it under "Withdrawn or corrected" in `findings.md`. Do not delete it silently.
- Findings go into these files, not into new ones. Raw runs, checkpoints and credentials stay out of the repository.

## Limits set by the owner

- Free CPU checks need no question. Anything that costs GPU money needs the owner's approval each time. Say what it does, what we learn and why it matters. The spend ledger is in the journal.
- A GPU job lasts at most ten minutes. Launch only with `scripts/stability_modal.py`. It refuses when the `--spent` you type plus the worst case passes its budget. It does not read the ledger, so take the number from there.
- The defaults stay as they are (noise .2, limit 1) until the owner decides otherwise.
- Do not use searches to judge levels. A search that finds no win proves nothing.
