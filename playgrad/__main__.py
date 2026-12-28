"""PlayGrad command line. Every command here is local and offline after setup."""
import argparse
import json
from pathlib import Path
import sys

from .files import inventory, read, write
from .runtime import AIM, AIM2D, CRAFT, THRUST, TASKS, LEVELS
from .supervisor import run

RECIPES = {AIM: "aim", AIM2D: "aim2d", THRUST: "thrust", CRAFT: "craft"}


def parser():
    root = argparse.ArgumentParser(prog="gamebench")
    sub = root.add_subparsers(dest="command", required=True)
    observe = sub.add_parser("observe")
    observe.add_argument("--task", choices=[THRUST, *LEVELS], required=True)
    observe.add_argument("--mode", choices=["pixels", "symbolic_flat", "symbolic_flat_padded", "symbolic_entity"], required=True)
    observe.add_argument("--action", type=json.loads, help="Optional single native action as JSON")
    observe.add_argument("--out", type=Path, required=True)
    inv = sub.add_parser("inventory")
    inv.add_argument("--upstream", default="upstream")
    inv.add_argument("--check", default="locks/inventory.json")
    for name in ("fixtures", "verify", "bundle", "plan", "play", "train", "evaluate", "replay"):
        c = sub.add_parser(name)
        if name not in ("play", "evaluate"):
            c.add_argument("--out", type=Path, required=True)
        if name in ("verify", "bundle"):
            c.add_argument("--phase", choices=["local"], default="local")
        if name == "bundle":
            c.add_argument("--levels", nargs="+",default=[])
            c.add_argument("--family-training",action="store_true")
            c.add_argument("--planar",action="store_true")
            c.add_argument("--family-tape",action="store_true")
            c.add_argument("--family-windows",action="store_true")
            c.add_argument("--dense",action="store_true")
            c.add_argument("--critic-precision",action="store_true")
            c.add_argument("--critic-replay",action="store_true")
            c.add_argument("--ppo-replay",action="store_true")
        if name in ("play", "train"):
            c.add_argument("--task", required=True, choices=[*TASKS, *LEVELS] + (["player1/all"] if name == "train" else []))
        if name == "train":
            c.add_argument("--method", choices=["pilot","ppo"], help="Defaults to the original pilot where available, otherwise local PPO")
            c.add_argument("--seed", type=int, default=90)
            c.add_argument("--max-run-seconds", type=int, default=600)
        if name == "evaluate":
            c.add_argument("--out", type=Path, help="Fresh output directory for GPU receipt replay")
            source = c.add_mutually_exclusive_group(required=True)
            source.add_argument("--run", type=Path)
            source.add_argument("--plan", type=Path)
            c.add_argument("--split", choices=["test"])
            c.add_argument("--frozen", action="store_true")
            c.add_argument("--runtime", choices=["original"], required=True)
        if name == "replay":
            c.add_argument("--trace", type=Path, required=True,
                           help="Single JSON trajectory or checksummed viewer branch archive")
        if name == "fixtures":
            for key, value in [("scope", "local"), ("split", "conformance"), ("suite", "all")]:
                c.add_argument("--"+key, choices=[value], default=value)
        if name == "plan":
            c.add_argument("--phase", choices=["gpu", "qualification", "research"], default="gpu")
            c.add_argument("--suite", choices=["all"], default="all")
            c.add_argument("--limits", type=Path)
            c.add_argument("--experiments", type=Path)
            for key, value in [("backend", "modal"), ("gpu", "L4")]:
                c.add_argument("--"+key, choices=[value], default=value)
            c.add_argument("--seed",type=int,choices=[90,92,93,94],default=92)
            c.add_argument("--check", choices=["integration-smoke", "matched-ppo", "matched-nablapo", "native-ppo", "native-shac", "native-nablapo", "matched-shac", "control-score", "family-planar", "family-probe", "family-tape", "family-train", "family-windows", "edge-probe", "ppo-replay", "critic-replay", "critic-lr", "critic-precision","dense-ppo","dense-nablapo","dense-shac","dense-lr","family-dense-nablapo","family-dense-shac","family-dense-ppo"],
                           default="integration-smoke")
            c.add_argument("--engine", choices=["control", "candidate"], default="control")
            c.add_argument("--dry-run", action="store_true", required=True)
            c.add_argument("--bundle", type=Path)
            c.add_argument("--max-calls", type=int, choices=[1], default=1)
            c.add_argument("--max-run-seconds", type=int, default=600)
            c.add_argument("--max-gpu-seconds", type=int, default=600)
    coverage = sub.add_parser("coverage")
    coverage.add_argument("--out", type=Path, default=Path("reports/coverage"))
    fetch = sub.add_parser("fetch")
    fetch.add_argument("--plan", required=True, type=Path)
    fetch.add_argument("--out", required=True, type=Path)
    fetch.add_argument("--id")
    report = sub.add_parser("report")
    report.add_argument("--runs", required=True, type=Path)
    report.add_argument("--out", required=True, type=Path)
    fork = sub.add_parser("fork")
    fork.add_argument("--task", required=True, choices=["demo/ball_edge"])
    fork.add_argument("--seed", type=int, default=17, choices=[17], help="Fixed deterministic fixture")
    fork.add_argument("--out", required=True, type=Path)
    return root


def training_command(args):
    """Build exactly one worker command. Only the outer CLI owns the deadline."""
    task, seed, out = args.task, str(args.seed), str(args.out)
    if not 0 <= args.seed < 2**32:
        raise ValueError("Expected a uint32 seed")
    if args.method == "ppo" or (args.method is None and task not in RECIPES):
        module = "scripts.player_epoch" if task.startswith("player1/") else "scripts.level_epoch"
        cmd = [sys.executable, "-m", module, out, "--worker", "--seed", seed]
        if task != "player1/all":
            cmd += ["--task", task]
        return cmd
    if task not in RECIPES:
        raise ValueError("No legacy pilot for this task. Use --method ppo")
    name = RECIPES[task]
    if name in ("craft", "aim2d"):
        return [sys.executable, "-m", f"playgrad.{name}_train", seed, out]
    return ["bash", "scripts/session.sh", name, seed, out]


def main():
    args = parser().parse_args()
    match args.command:
        case "coverage":
            from .coverage import write_report
            data = write_report(args.out)
            print(data["count"])
            if data["missing_local"] or data["unexpected_local"]:
                raise SystemExit(1)
        case "fork":
            from scripts.edge_demo import build
            print(build(args.out))
        case "fetch":
            from .journal import fetch
            location, status = fetch(args.plan, args.out, args.id)
            print(location, status)
            if status != "completed":
                raise SystemExit(1)
        case "report":
            if args.out.name == "release" or (args.runs/"modal-ledger").is_dir():
                from .release import report
            else:
                from scripts.phase2 import main as report
            if not report(args.runs, args.out):
                raise SystemExit(1)
        case "inventory":
            m = inventory(args.upstream, args.check)
            print(f'{len(m["kinetix"])} canonical levels, {len(m["extra"])} extra, {len(m["player1"])} games')
            print(json.dumps(TASKS, indent=2))
        case "fixtures":
            from .fixtures import generate
            generate(args.out)
        case "observe":
            from .observations import export
            print(export(args.task, args.mode, args.out, args.action))
        case "train":
            print(run(training_command(args), args.out, args.max_run_seconds))
        case "evaluate":
            import subprocess
            if args.plan:
                if args.out:
                    raise SystemExit("--out requires a GPU run directory")
                if not args.frozen or args.split != "test":
                    raise SystemExit("Use --split test --frozen with a research plan")
                from .research import verify_plan
                try:
                    verify_plan(args.plan)
                except ValueError as error:
                    raise SystemExit(str(error)) from error
                return
            if args.split or args.frozen:
                raise SystemExit("Single-run development replay has no blind split")
            if (args.run/"receipt.json").is_file():
                if not args.out:
                    raise SystemExit("Use --out with a new directory to preserve the GPU trial")
                subprocess.run(["timeout","-k","5","540",sys.executable,"-m","scripts.rescore",
                                args.run,args.out],check=True)
                return
            if args.out:
                raise SystemExit("Expected a GPU receipt directory for --out")
            summary = args.run/"evaluation.json"
            method = read(summary).get("method") if summary.is_file() else None
            if method in ("single_scene_ppo", "masked categorical PPO"):
                module = "reference.level_epoch" if method=="single_scene_ppo" else "reference.player_epoch"
                command = [sys.executable, "-m", module, str(args.run)]
                if module=="reference.player_epoch":
                    command.append(str(args.run))
                subprocess.run(["timeout", "-k", "5", "540", *command], check=True)
                return
            name = read(args.run/"config.json")["values"]["task.env"]
            subprocess.run(["bash", "scripts/original.sh", name, args.run], check=True, timeout=540)
        case "play":
            from .viewer import serve
            serve(args.task)
        case "replay":
            from zipfile import is_zipfile
            if is_zipfile(args.trace):
                from .branch_archive import verify as verify_branches
                print(json.dumps(verify_branches(args.trace, args.out)))
                return
            from .runtime import replay
            trace = read(args.trace)
            if "frames" in trace:
                frames = trace["frames"]
                trace = dict(task=trace["task"], state=frames[0]["state"],
                             actions=[frame["action"] for frame in frames[1:]])
            write(args.out, replay(trace["task"], trace["state"], trace["actions"]))
        case "verify":
            from .report import verify
            verify(args.out)
        case "bundle":
            from .handoff import bundle
            bundle(args.out, args.levels, args.family_training, args.ppo_replay, args.family_windows, args.critic_replay, args.critic_precision,args.dense,args.planar,family_tape=args.family_tape)
        case "plan":
            if args.phase != "research" and args.experiments:
                raise ValueError("Experiments are only valid for research")
            if args.phase == "research":
                from .research import plan as register
                if (args.bundle or not args.experiments or not args.limits or
                        args.max_run_seconds != 600 or args.max_gpu_seconds != 600):
                    raise ValueError("Provide locked --experiments and --limits without a bundle")
                data = register(args.out, args.experiments, args.limits)
                print(data["registration_sha256"], len(data["cells"]), "proposed jobs", data["blockers"])
            elif args.phase == "qualification":
                from .qualification import build_plan
                if args.bundle or args.max_run_seconds != 600 or args.max_gpu_seconds != 600:
                    raise ValueError("Use the fixed qualification limits without a bundle")
                print(build_plan(args.limits or Path("configs/budgets/qualification.toml"), args.out)["totals"])
            else:
                if not args.bundle:
                    raise ValueError("Provide a verified --bundle")
                from .handoff import plan
                plan(args)


if __name__ == "__main__":
    main()
