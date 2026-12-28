# Writing a controller for one level

Goal: `solutions/<size>_<name>.py`, a short hand-written controller that wins the level in both games. It proves that the level can be completed, and it is a test that keeps
working when the level or the physics changes a little. Read the top of `solutions/run.py` for the interface and `solutions/s_h7_unicycle_left.py` as an example.

From the repository root:

```bash
PYTHONPATH=. .venv/bin/python -m solutions.run --describe LEVEL
PYTHONPATH=. .venv/bin/python -m solutions.run --ours --trace 8 LEVEL
JAX_PLATFORMS=cpu PYTHONPATH=.:upstream/Kinetix .venv-kinetix/bin/python -m solutions.run --picture FILE.png LEVEL
```

The second takes seconds, the third under a minute for small levels and two or three for large ones. So work out the idea from the description, tune with `--ours`, then confirm in the original.

- Done means `"ok": true` in both games: the authored start won, and at least `WINS` of the 16 varied cases. Aim for `WINS = .9`. Go lower, never below .5, only when a varied
  case truly cannot be won or the level is chaotic, and say why in a comment.
- Think it through like a control problem: what must touch what, which input moves it, which feedback keeps it on course. Physical reasons beat tuned numbers.
- Only `numpy` and `math`. React to `q` and `v`. No recorded command lists, no file access, no search for lucky commands. Trying a few values of a parameter is fine.
- Check these rules before you report: `PYTHONPATH=. .venv/bin/python -m pytest -q tests/test_solutions.py -k only_reacts`
- Change nothing except your own file. Do not edit the levels, `run.py` or the tests, and do not read the commands in `docs/level-check.json`. If the harness or a level looks wrong, report it.
- If it does not work after an honest effort, say so and leave the best attempt out of the repository. A failure does not show that the level is impossible. State what blocks it.
- Do not commit. Several people work in this folder at the same time on four shared cores, so run one game at a time.
