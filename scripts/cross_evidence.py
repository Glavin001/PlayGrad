"""Check original-runtime scores and report effects of masking unused source commands."""
import numpy as np

from playgrad.files import read, sha, write
from scripts.transfer_panel import ROOT, LARGE, ACTORS, summarize, require
from scripts.official_kinetix_random import LEVELS, ATTEMPTS


def completed(metric):
    counts = np.asarray(metric["wins_by_level"])
    require(counts.shape == (LEVELS,) and np.isin(counts, (0, ATTEMPTS)).all()
            and int(counts.sum()) == metric["wins"], "Wrong deterministic attempt counts")
    wins = counts > 0
    require(metric["fraction_solved_at_least_once"] == wins.mean() == metric["solve_rate"],
            "Solve rate drift")
    lengths = np.asarray(metric["episode_lengths"])
    returns = np.asarray(metric["episode_returns"])
    require(lengths.shape == returns.shape == (LEVELS,) and ((lengths>=1) & (lengths<=256)).all()
            and np.isfinite(returns).all(), "Invalid original episodes")
    return set(np.flatnonzero(wins).tolist())


def original_commands(root, panel):
    archive = read(root/"commands/results.json")
    require(archive["summary"] == sha(root/"summary.json") and archive["source"] == sha("reference/command_ablation.py"),
            "Unverified ablation")
    cases = archive["cases"]
    runs = panel["runs"]
    require(set(cases) == set.union(*(set(r["cases"]) for r in runs.values())), "Incomplete controls")
    for level, case in cases.items():
        tape = root/"commands"/(level+".npz")
        require(sha(tape) == case["trace_sha256"] and set(case["restricted"]) ==
                {job for job, run in runs.items() if level in run["cases"]}, "Wrong control trace")
        with np.load(tape) as z:
            values = dict(z)
        for job, result in {"noop":case["noop"], **case["restricted"]}.items():
            a, r, x = (values[job+"_"+k] for k in ("actions","rewards","observations"))
            n = result["steps"]
            require(a.shape == (n,6) and r.shape == (n,) and x.shape[0] == n
                    and 0 < n <= 256 and np.isfinite(x).all() and np.isfinite(a).all(),
                    "Incomplete control trajectory")
            np.testing.assert_allclose(r.sum(), result["score"], atol=5.e-6, rtol=0)
            if job == "noop":
                require(not a.any(), "Nonzero idle command")
                continue
            row = runs[job]["cases"][level]
            used = runs[job]["active"]
            require(not a[:,[k for k in range(6) if k not in used]].any(), "Unexpected command")
            if not row["shared"]:
                require(result == case["noop"], "Disjoint commands affected gameplay")
                np.testing.assert_array_equal(x, values["noop_observations"])
                np.testing.assert_array_equal(r, values["noop_rewards"])
            if row["shared"] == row["active"]:
                require(result["won"] == (row["final"]["event"]=="goal"), "Redundant mask changed goal")
                with np.load(root/"episodes"/job/level/"final/native.npz") as source:
                    np.testing.assert_array_equal(x, source["observations"])
                    np.testing.assert_array_equal(r, source["rewards"])
                    np.testing.assert_array_equal(a[:,used], source["actions"][:,used])
    return cases


def procedural(root, size, group, lock):
    base = root/"procedural"/size
    panel = read(base/"panel.json")
    controls = read(root/"controls"/(size+".json"))
    require(controls["sample"] == panel["sample"] and len(panel["sample"]) == 64
            and controls["size"] == panel["size"] == size
            and controls["source"] == sha("reference/transfer_random_controls.py")
            and panel["source"] == sha("reference/transfer_random.py")
            and panel["protocol"] == sha(root/"protocol.json"), "Panel mismatch")
    sampler = panel["sampler"]
    require(sampler["script_sha256"] == sha("scripts/official_kinetix_random.py")
            and sampler["level_count"] == LEVELS and sampler["attempts_per_level"] == ATTEMPTS
            and sampler["level_key"] == 100 and sampler["filter_levels"], "Changed level source")
    require(set(panel["results"]) == {f"{job}/{key}" for job in group for key in ACTORS},
            "Incorrect run list")
    data, unique = {}, {}
    for job, run in group.items():
        source = lock["runs"][job]
        outcomes = {}
        for stage in ACTORS:
            row = read(base/job/(stage+".json"))
            key = row["weights"]
            require(row["panel"] == panel["sample"] and row["source"] == panel["source"]
                    and row["actor"] == source["checkpoints"][stage]["sha256"]
                    and row["update"] == source["checkpoints"][stage]["update"]
                    and row["tape"] == sha(root/"episodes"/job/source["level"]/stage/"native.npz")
                    and np.isfinite(row["original_command_max_error"]), "Wrong deployment policy")
            if row["reused_from"]:
                prior = read(base/(row["reused_from"]+".json"))
                require(not prior["reused_from"] and prior["weights"] == key
                        and row["metrics"] == prior["metrics"], "Invalid weight reuse")
            unique[key] = row["metrics"]
            outcomes[stage] = completed(row["metrics"])
        scores = controls["scores"]
        ref = scores["unmasked"]["job"]
        require(scores["unmasked"]["metrics"] == read(base/ref/"final.json")["metrics"],
                "Control replay failed")
        for arm, channels in (("source",run["active"]), ("other", sorted(set(range(6))-set(run["active"]))),
                              ("noop",[]), ("unmasked",list(range(6)))):
            record = scores[job+"/"+arm] if arm in ("source","other") else scores[arm]
            require(record["channels"] == channels and record["actor"] ==
                    lock["runs"][record["job"]]["checkpoints"]["final"]["sha256"]
                    and (arm in ("noop","unmasked") or record["job"] == job), "Wrong mask or weights")
            outcomes[arm] = completed(record["metrics"])
        a,b = outcomes["initial"], outcomes["final"]
        data[job] = {**{k:len(v) for k,v in outcomes.items() if k!="unmasked"},
                     "gained":len(b-a), "lost":len(a-b), "retained":len(b & outcomes["source"]),
                     "final_without_idle":len(b-outcomes["noop"]),
                     "only_full":len(b-outcomes["noop"]-outcomes["source"]-outcomes["other"])}
    return dict(runs=data, unique_policies=len(unique), panel=panel["sample"],
                control_sha256=sha(root/"controls"/(size+".json")), sample_sha256=sha(base/"panel.json"))


def verify(root):
    results = summarize(root)
    lock = read(root/"protocol.json")
    require(results == read(root/"summary.json"), "Named panel changed")
    commands = original_commands(root, results)
    rows, random = {}, {}
    for job, run in results["runs"].items():
        out = [k for k,v in run["cases"].items() if not v["training"]]
        won = set(run["outside_wins"])
        retained = {k for k in out if commands[k]["restricted"][job]["won"]}
        rows[job] = dict(tested=len(out), initial=run["outside_counts"]["initial"].get("goal",0),
                         final=len(won), source=len(retained), retained=sorted(won & retained),
                         gained_with_mask=sorted(retained-won), disjoint=run["disjoint_wins"])
    for size in sorted({r["level"][0] for r in lock["runs"].values()}):
        group = {k:v for k,v in results["runs"].items() if lock["runs"][k]["level"][0]==size}
        random[size] = procedural(root, size, group, lock)
    return dict(named=rows, random=random, idle_named=sum(c["noop"]["won"] for c in commands.values()),
                summary=sha(root/"summary.json"), control=sha(root/"commands/results.json"))


if __name__ == "__main__":
    for root in dict.fromkeys((ROOT, LARGE)):
        if root != ROOT and not (root/"controls/l.json").exists():
            continue
        report = verify(root)
        write(root/"evidence.json", report)
        print(root, report["named"])
