import argparse
from pathlib import Path

from playgrad.files import write
from playgrad.levels import Level, rollout
from . import MODES, MUTATIONS, sample


def main():
    parser = argparse.ArgumentParser(description="Generate and exercise procedural Kinetix scenes.")
    parser.add_argument("--mode", choices=MODES, default="random")
    parser.add_argument("--size", choices=("s", "m", "l"))
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--split-root", action="store_true",
                        help="Split the seed like the pinned batched sampler. Save selected level RNGs in the manifest.")
    parser.add_argument("--filter-steps", type=int, default=0)
    parser.add_argument("--ratio", type=int, default=2)
    parser.add_argument("--level", dest="levels", action="append", default=[])
    parser.add_argument("--mutate", dest="mutations", nargs="+", choices=MUTATIONS, default=[])
    parser.add_argument("--out", type=Path, default=Path("runs/procedural"))
    args = vars(parser.parse_args())
    out = args.pop("out")
    log = {}
    scenes = sample(**args, log=log)
    log.update(levels=args["levels"], traces=[])
    for i, scene in enumerate(scenes):
        write(out/f"{i}.json", scene)
        level = Level(f"sample{i}", scene=scene)
        log["traces"].append(rollout(level, [.5]*6))
    write(out/"manifest.json", log)
    print(f"{len(scenes)} scenes and MuJoCo traces saved in {out}")


if __name__ == "__main__":
    main()
