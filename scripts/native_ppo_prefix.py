"""Verify the interrupted PPO schedule, with learning evidence evaluated independently."""
import argparse
import math
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from playgrad.files import read, sha
from scripts.native_ppo_plan import FAMILIES, decision_limit, matched_recipe
from scripts.native_ppo_score import source_record
from scripts.official_nabla import require
from scripts.wandb_inventory import record


def verify(folder):
    data = read(folder/"update.json")
    receipt = read(folder/"receipt.json")
    reservation = read(folder/"reservation.json")["plan"]
    settings = read(folder/"effective.json")
    spec = reservation["official"]
    task = spec["task"]
    recipe = matched_recipe(task)
    expected = recipe["normalized"]
    original = spec["check"] == "kinetix-jax2d-prefix"
    build = spec
    if original:
        # Budget verification uses the corresponding historical stock release
        # manifest. No engine library is loaded or required by the original.
        if task == "l/h4_cartpole":
            build = read("reports/official/results/transfer-cartpole-001/verified.json")["engine"]
        else:
            ref = Path("reports/modal")/f"transfer-{FAMILIES[task]}-001"
            lib = read(ref/"reservation.json")["plan"]["official"]["library"]
            build = {"key":lib.removesuffix(".so").split("_")[-1]}
        require(not {"library","key","engine_version"} & spec.keys() and data["jax"] == "0.9.0"
                and data["source"] == "original", "Original PPO runtime mismatch")
    limit, comparison = decision_limit(expected, build, task)
    require(spec["scene"] == recipe["level_sha256"] and recipe["argv"] == data["argv"]
            and spec["seed"] == expected["seed"] == 0 and data["profile"] == "matched"
            and receipt["gpu"] == "L4" and receipt["status"] == "completed"
            and not receipt["protocol_violation"] and receipt["returncode"] == 0
            and folder.name.rsplit("-",1)[0] == spec["check"], "Unexpected experiment")
    require(spec["comparison_sha256"] == comparison and task == data["level"] and
            spec["check"] in ("kinetix-ppo-prefix","kinetix-jax2d-prefix") and spec["updates"] == limit == data["stop_update"]
            and data["trainer_sha256"] == sha("upstream/Kinetix/experiments/ppo.py")
            and all(expected[k] == v for k, v in settings.items())
            and settings["num_updates"] == data["schedule_updates"] == 81920, "PPO recipe drift")
    require(read(folder/"terminal.json")["status"] == "completed"
            and read(folder/"launcher.json")["sha256"] == spec["launcher"]
            and read(folder/"cache.json") == ({} if original else {spec["library"]:spec["sha256"]}), "PPO job drift")
    require(all(Path(k).name == k and not (folder/k).is_symlink()
                and sha(folder/k) == v for k,v in receipt["hashes"].items()), "Receipt mismatch")
    if not original:
        source = source_record(folder.name,folder.parent)
        require(len(source["actors"]) == len(data["checkpoints"]), "Incomplete policies")
    meta = read(folder/"evaluation.json")
    end = data["checkpoints"][-1]
    require(meta["backend"] == ("jax2d" if original else "nabla_cuda") and meta["updates"] == end["update"]
            and meta["optimizer_steps"] == end["optimizer_steps"] and meta["decisions"] == end["decisions"]
            and meta["platform"] == "NVIDIA L4", "Incorrect endpoint")
    history = record(folder)["history"]
    completed = data.get("completed_updates", limit)
    require(len(history) == completed+1 and history[-1]["decisions"] == completed*expected["num_train_envs"]*expected["num_steps"],
            "Incomplete iteration history")
    elapsed = 0
    for point in data["history"]:
        elapsed += point["step_seconds"]
        require(math.isclose(elapsed,point["update_seconds_total"]) and point["elapsed_seconds"] >= elapsed,
                "Invalid elapsed time")
    return data


def collect(name):
    require(re.fullmatch(r"kinetix-(?:ppo|jax2d)-prefix-[0-9]{3}",name), "Unexpected run")
    src = Path("runs/modal-ledger")/name
    dst = Path("reports/modal")/name
    require(not dst.exists() and not src.is_symlink(), "Use a new archive")
    allowed = {"app.json","cache.json","call.json","launcher.json","receipt.json","reservation.json"}
    require({p.name for p in src.iterdir()} == allowed | set(read(src/"receipt.json")["hashes"])
            and all(p.is_file() and not p.is_symlink() for p in src.iterdir()), "Unexpected device outputs")
    with TemporaryDirectory(dir=dst.parent) as temp:
        staged = Path(temp)/name
        shutil.copytree(src,staged)
        verify(staged)
        staged.rename(dst)
    return dst


def summary(folder):
    data = verify(folder)
    receipt = read(folder/"receipt.json")
    runs = Path("reports/official/results")/folder.name
    original, simulator = (read(runs/f) for f in ("original.json","simulator.json"))
    training = data["history"]
    require(original["attempts"] == simulator["attempts"] == 20 and
            original["evaluation_seed"] == simulator["evaluation_seed"] == 1 and
            original["steps"] == simulator["steps"] == 256 and
            original["dense_reward_scale"] == simulator["dense_reward_scale"] == 0.1,
            "Unmatched evaluation protocols")
    rows = []
    for point, engine, ref in zip(data["checkpoints"], simulator["checkpoints"], original["checkpoints"],strict=True):
        i = point["update"]
        require(i == engine["update"] == ref["update"] and
                point["params_sha256"] == engine["sha256"] == ref["sha256"], "Policy mismatch")
        seconds = training[i-1]["elapsed_seconds"] if i else 0
        rows.append(f"| {i} | {point['decisions']:,} | {seconds:.2f} | {engine['wins']} | {ref['wins']} | "
                    f"{engine['episode_returns']:.4f} | {ref['episode_returns']:.4f} | "
                    f"{engine['episode_lengths']:.1f} | {ref['episode_lengths']:.1f} |")
    # A retrospective peak based on Kinetix test outcomes would leak evaluation information.
    return "\n".join([
        f"# {data['level']} PPO on native NablaEngine",
        "",
        f"One uninterrupted seed-0 run stopped at {data.get('completed_updates',data['stop_update'])} of {data['schedule_updates']:,} scheduled updates. "
        f"The last snapshot records {point['decisions']:,} decisions and {point['optimizer_steps']:,} Adam steps. "
        "The planned cap uses the longest complete PPO rollout within the 99,999,744-decision NablaPO schedule. "
        "Neither the learning schedule nor any learner settings were shortened.",
        "",
        f"[Device receipt](../../../modal/{folder.name}/receipt.json) · [Every update](../../../modal/{folder.name}/update.json) · "
        f"[NablaEngine](../../results/{folder.name}/simulator.json) · [Original Jax2D](../../results/{folder.name}/original.json)",
        "",
        "Each cell counts wins in 20 stochastic first episodes. Both evaluators load the same frozen checkpoint, action distribution and "
        "observation contract on the same authored start. Runtime-specific random number and arithmetic implementations may differ. "
        "These are aggregate scores. Individual outcomes across simulators were not paired.",
        "",
        "| Update | Decisions | Training s | Engine wins | Original wins | Engine return | Original return | Engine length | Original length |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        f"Compilation took {data['compile_seconds']:.2f} s. Synchronized updates took {training[-1]['update_seconds_total']:.2f} s. "
        f"The whole {receipt['gpu']} call took {receipt['seconds']:.2f} s, estimated at ${receipt['execution_estimate_usd']:.4f}. "
        "Training seconds start after compilation and include prior snapshot overhead. Independent scoring is separate.",
        "",
        "The original trainer supplies the rollout, reward, optimizer, RNG progression and reset rules. "
        "Frozen authored-level evaluation replaces inline logging and the separate random-level panel. "
        "We save at initialization, after the first update, at the upstream evaluation interval and at the decision cap. "
        "All saved states include the critic, optimizer, RNG and live environments. "
        "NablaPO used a deterministic EMA actor, a different GPU "
        "and one evaluation start. This test cannot identify an optimizer speedup or establish a full-release PPO score.",
        ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--collect",action="store_true")
    args = parser.parse_args()
    if args.collect:
        print(collect(args.name))
    else:
        print(summary(Path("reports/modal")/args.name),end="")
