"""Generate evidence from this checkout, never infer port coverage from inventory."""
import os
import platform
import subprocess
import sys
from pathlib import Path

from .files import inventory, read, sha, write
from .runtime import TASKS, LEVELS


def output(*args):
    result = subprocess.run(args, text=True, stdout=subprocess.PIPE)
    if result.returncode:
        print(result.stdout)
        result.check_returncode()
    return result.stdout.strip()


def revision():
    return output("git", "rev-parse", "HEAD")


def tree_hash():
    import hashlib
    files = [p for folder in ["playgrad", "reference", "scripts", "configs", "tests", "locks"]
             for p in Path(folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")]
    files += [Path(x) for x in ["Dockerfile.cpu", "Dockerfile.cuda", "compose.yaml", "gamebench"]]
    return hashlib.sha256("".join(f"{p}:{sha(p)}" for p in sorted(files)).encode()).hexdigest()


def verify(out):
    import jax
    from . import checks
    from .engine import check_codegen, load_case
    from .fixtures import hashes

    out = Path(out)
    root = out.parent
    root.mkdir(exist_ok=True, parents=True)
    subprocess.run(["bash", "scripts/sources.sh"], check=True)
    checks_run = []
    for venv in [".venv", ".venv-kinetix", ".venv-player"]:
        cmd = ["uv", "pip", "check", "--python", f"{venv}/bin/python"]
        subprocess.run(cmd, check=True)
        checks_run.append(" ".join(cmd))
    m = inventory()
    if jax.default_backend() != "cpu" or read("fixtures/hashes.json") != hashes(Path("fixtures")):
        raise ValueError("Wrong platform or stale fixtures")
    k, p = read("fixtures/kinetix.json"), read("fixtures/player.json")
    if set(k) != set(m["kinetix"]) or set(p) != {g["game_id"] for g in m["player1"]}:
        raise ValueError("Reference coverage changed")
    tasks = {}
    for suite, values in [("kinetix", k), ("player1", p)]:
        for name, result in values.items():
            task = f"{suite}/{name}"
            good = (result.get("finite_obs") and result.get("finite_reward")
                    and result.get("timestep") == 1 and "error" not in result
                    if suite == "kinetix" else isinstance(result, list) and len(result) >= 2)
            tasks[task] = dict(inventoried=True, reference="load+step" if suite == "kinetix" else "reset+step",
                               reference_passed=good, playable=task in TASKS or task in LEVELS,
                               gpu_verified=False, release_qualified=False)
    if not all(t["reference_passed"] for t in tasks.values()):
        raise ValueError([t for t, row in tasks.items() if not row["reference_passed"]])

    cmd = [sys.executable, "-m", "pytest", "-q", "tests"]
    tests = output(*cmd)
    checks_run.append("python -m pytest -q tests")
    print(tests)
    if "skipped" in tests or "xfailed" in tests:
        raise RuntimeError("Unexpected skipped CPU test")
    trace = dict(aim=checks.compare_aim(p["base_3d_aim"]),
                 crafting=checks.compare_craft(p["base_2d_ui_crafting"]), thrust=checks.compare_physics())
    from .motion import compare
    motion = compare(root/"motion.json")
    write(root/"comparisons.json", trace)
    write(root/"branches.json", checks.branch_checks())
    codegen = check_codegen(load_case("fixtures")[0])
    compilation = Path("reports/nvcc.json")
    if compilation.exists():
        build = read(compilation)
        matched = all(build["units"].get(name) == h for name, h in codegen["units"].items())
        codegen["matching_prior_build"] = matched and build["target"] == codegen["target"]
    write(root/"engine-codegen.json", codegen)
    machine = dict(python=platform.python_version(), arch=platform.machine(), os=platform.freedesktop_os_release()["PRETTY_NAME"],
                   compiler=output("g++", "--version").splitlines()[0], jax=jax.__version__,
                   playwright=output(".venv-player/bin/python", "-m", "playwright", "--version"),
                   chromium=[x.name for x in Path(os.environ["PLAYWRIGHT_BROWSERS_PATH"]).glob("chromium_headless_shell-*")],
                   cpu=Path("/sys/fs/cgroup/cpu.max").read_text().strip(),
                   memory=Path("/sys/fs/cgroup/memory.max").read_text().strip())
    deferred = ["Manual viewer review", "NVIDIA forward and reverse execution", "Native RGB sensor output",
                "NablaEngine contact fidelity", "Measured compiler cache reuse", "Matched GPU learning comparison"]
    pilot = {}
    for name in ("aim", "aim2d", "thrust", "craft"):
        folder = Path("reports/pilot") / name
        pilot[name] = dict(evaluation=read(folder/"evaluation.json"), session=read(folder/"terminal.json"))
        if name != "craft":
            original = read(folder/"original.json")
            pilot[name]["original"] = {
                label: sum(row.get("reward", row.get("success")) > 0 for row in original if row["actor"] == label)
                for label in ("initial", "trained")}
    report = dict(base_git_revision=revision(), source_sha256=tree_hash(), machine=machine, tests=tests,
                  saved_pilots=pilot, codegen=codegen, motion=motion,
                  checks=checks_run, backends=TASKS, status="cpu_checks_passed", human_signoff=False,
                  coverage=dict(kinetix_stepped=len(k), player_stepped=len(p), local_examples=len(TASKS)+len(LEVELS),
                                gpu_verified=0, release_qualified=0), tasks=tasks, deferred=deferred,
                  fixtures=read("fixtures/hashes.json"), numerical=checks.numerical(root),
                  traces=["fixtures/player.json", "fixtures/thrust.json", "fixtures/kinetix.json",
                          str(root/"comparisons.json"), str(root/"branches.json")])
    write(out.with_suffix(".json"), report)
    lines = ["# PlayGrad local verification", "", f"Base revision `{revision()}`", "",
             f"Source and lock digest `{report['source_sha256']}`", "",
             f"{tests.splitlines()[-1]}. All {len(k)} Kinetix levels loaded and stepped. All {len(p)} browser games reset and stepped.",
             "Four local examples passed scripted and browser controls. Human review is pending.",
             "No GPU or release qualification is claimed.", "", "## Paired checks", "",
             "Aim matched the seeded camera, target positions, hit and miss. Crafting matched slots, score and next request.",
             f"Across {motion['pairs']} short pairs, {motion['event_disagreements']} event mismatches and {motion['above_five_percent']} pairs with at least one field above 5% p95 error. See motion.json.",
             "MuJoCo uses a different contact solver from Jax2D. Errors below use the level diagonal.",
             "", "| Thrust | Decisions compared | First event mismatch | First 8 p95 position error | Peak error |",
             "|---|---:|---|---:|---:|"]
    for name, t in trace["thrust"].items():
        lines.append(f"| {name} | {len(t['trace'])} | {t['first_event_mismatch'] or 'none'} | "
                     f"{t['early_p95']['position']:.3%} | {t['max_position_error']:.3%} |")
    lines += ["", "The strong trace ends at decision 40. Later contact behavior can diverge.",
              f"NablaEngine generated {len(codegen['units'])} source units for sm_89 on CPU."]
    if codegen.get("matching_prior_build"):
        lines.append("The source hashes match the local ARM64 compilation in `reports/nvcc.json`.")
    lines += ["", "## Saved CPU pilots", "",
              "One seed per task. Times include process startup, training and local evaluation. Original runtime replays ran separately.",
              "", "| Pilot | Initial | Trained | Elapsed |", "|---|---:|---:|---:|"]
    for name, row in pilot.items():
        def score(label):
            detail = row["evaluation"][label]
            if name in ("aim","aim2d"):
                return f"{detail['hit_rate']:.2%} hits"
            if name == "thrust":
                return f"{row['original'][label]}/33 successes"
            return f"{detail['completed']}/{detail['trials']} completed"
        label = "thrust (analytic diagnostic)" if name == "thrust" else name
        lines.append(f"| {label} | {score('initial')} | {score('trained')} | {row['session']['elapsed_seconds']:.2f} s |")
    lines += ["", "Aim uses 1,024 one-shot trials with angular errors as input. Thrust counts the named level and 32 variants in Jax2D.",
              "Craft learns recipe selection with scripted open and collect actions. See the README for task boundaries.",
              "", "## Evidence", "", *[f"- `{x}`" for x in report["traces"]],
              "", "## Deferred", "", *[f"- {s}" for s in deferred], "", "## Reproduce", "",
              "Run the CPU commands in README.md, then `gamebench verify --phase local --out reports/phase1`.",
              "The offline plan in the README is the next GPU preparation step. It cannot submit jobs."]
    out.with_suffix(".md").write_text("\n".join(lines)+"\n")
    print(report["coverage"])
