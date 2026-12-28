"""One matched native-reward Kinetix learner, with all update boundaries retained."""

import argparse
from pathlib import Path

from playgrad.family_task import verify_planar_states
from playgrad.files import read
from scripts import family_train
from scripts.dense_checkpoint import capture


def train(package, seed, out, updates=64, method="nablapo", *, planar=False):
    with capture(out, updates, method):
        result = family_train.train(
            package, seed, out, updates, method=method, dense=True, planar=planar
        )
    history = read(out / "history.json")
    if history["method"] != method or [r["env_steps"] for r in history["rows"]] != [
        128 * u for u in result["checkpoints"]
    ]:
        raise RuntimeError("Incomplete matched family history")
    if planar:
        verify_planar_states(out, updates, method)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("out", type=Path)
    parser.add_argument("--updates", type=int, default=64)
    parser.add_argument("--method", choices=("nablapo", "shac"), default="nablapo")
    parser.add_argument("--planar", action="store_true")
    args = parser.parse_args()
    print(train(args.package, args.seed, args.out, args.updates, args.method, planar=args.planar))
