"""Run one part of the separately locked large layout in the original interpreter."""
import argparse
from scripts.transfer_panel import ROOT, LARGE, check_lock, require
from scripts.official_nabla import package_check


def main(part):
    require(ROOT == LARGE, "Use the large panel root")
    package_check("cheetah-run")
    if part == "episodes":
        from reference.native_transfer_panel import evaluate
        evaluate(check_lock(), "l", ROOT/"episodes")
    elif part == "commands":
        from reference.command_ablation import run
        run(ROOT/"commands")
    elif part == "controls":
        from reference.transfer_random_controls import run
        run("l", ROOT/"controls")
    else:
        from reference.transfer_random import run
        run("l", ROOT/"procedural", preflight=part=="preflight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["episodes","commands","controls","preflight","procedural"])
    main(parser.parse_args().part)
