"""NablaPO's released training command for any task family, with full-precision copies and an input check.

python -m playgrad.train_any CONFIG --out DIR [--set KEY=VALUE ...] [--original]

The released learner fits the actor to bfloat16 copies of its inputs but acts on float32. By default we keep float32 copies
(docs/stability-journal.md) and stop if the input check of playgrad/inputs.py still finds distorted inputs.
--original  the unmodified learner, as a labelled baseline. The check then only warns.
Each run records which one it used in run.jsonl, under task.inputs.copies_rounded.
"""
import sys


def prepare(original=False):
    """Call before anything imports the learner."""
    if not original:
        from playgrad.stability.arms import install as patch
        patch("full-precision", probes=False)
    from playgrad.inputs import install
    install(strict=not original)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    prepare("--original" in argv)
    from nablapo.cli.train import main as train
    return train([a for a in argv if a != "--original"])


if __name__ == "__main__":
    sys.exit(main())
