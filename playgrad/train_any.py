"""NablaPO's released training command for any task family, with the input check of playgrad/inputs.py.

python -m playgrad.train_any CONFIG --out DIR [--set KEY=VALUE ...] [--full-precision] [--strict]

--full-precision  fit the actor to float32 copies of its inputs instead of bfloat16. No task has to change.
--strict          stop instead of warning when the check fails.
"""
import sys


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--full-precision" in argv:  # before anything imports the learner
        from playgrad.stability.arms import install as patch
        patch("full-precision", probes=False)
    from nablapo.cli.train import main as train
    from playgrad.inputs import install
    install("--strict" in argv)
    return train([a for a in argv if a not in ("--strict", "--full-precision")])


if __name__ == "__main__":
    sys.exit(main())
