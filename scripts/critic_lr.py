"""One-update learning-rate interventions at 256 historical H4 starts. No chaining."""
import argparse
from dataclasses import replace
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

import numpy as np

from playgrad.files import read, sha, write
from reference.h4_dense import GAPS, batch_actor, simulator, summarize

RUN = Path("reports/modal/critic-replay-001/task")
HISTORY = Path("reports/critic-audit/dense.json")
FULL, LOW = .003, .0006
PANEL = range(129, 145)
ARMS = ("control", "lower")


def rates():
    """Use the identical upstream regression factory with a one-field config diff."""
    from scripts.critic_updates import regression

    cfg, spec, optim, base = regression(RUN)
    if cfg.targets.lr != FULL or cfg.targets.steps != 4:
        raise ValueError("Unexpected historical target optimizer")
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        shutil.copyfile(RUN/"policy_spec.json", folder/"policy_spec.json")
        source = (RUN/"config.resolved.toml").read_text()
        head, section = source.split("[learner.targets]\n")
        section, rest = section.split("\n[", 1)
        section = section.replace(f"lr = {FULL}\n", f"lr = {LOW}\n")
        (folder/"config.resolved.toml").write_text(head+"[learner.targets]\n"+section+"\n["+rest)
        other, alt_spec, _, lower = regression(folder)
    if other != replace(cfg, targets=replace(cfg.targets, lr=LOW)) or spec != alt_spec:
        raise ValueError("Intervention must change only learner.targets.lr")
    return spec, optim, (base, lower)


def arrays(actor):
    return [np.asarray(x) for x in (*actor["obs_norm"], *(z for pair in actor["net"] for z in pair))]


def diff(a, b):
    """CPU parameter reconstruction errors and size of the weight update."""
    d = np.concatenate([(x-y).reshape(-1).astype(float) for x, y in zip(a[2:], b[2:], strict=True)])
    return float(np.max(abs(d))), float(np.linalg.norm(d))


def starts():
    # Match the float32 subtraction order of original Kinetix, including x - (x - gap).
    q = np.float32(read("fixtures/h4-reset.json")["q"])
    x = np.zeros((len(GAPS), 4), np.float32)
    x[:, 0] = q[0] - (q[0] - np.float32(GAPS))
    x[:, 1] = q[1] - q[7]
    return x


def raw_stats(raw, old):
    d = raw.astype(float) - old
    return dict(signed=float(d.mean()), mean_abs=float(abs(d).mean()), maximum=float(abs(d).max()),
                saturation=int((abs(raw) >= 1).sum()))


def replay(out):
    start = time.monotonic()
    import jax
    from nablapo.core import checkpoint
    from nablapo.core.trainer import jax_setup
    from nablapo.nets import actor

    jax_setup()
    if jax.default_backend() != "cpu":
        raise ValueError("Expected CPU")
    spec, opt, functions = rates()
    template = actor.init(jax.random.PRNGKey(0), spec)
    opt_template = opt.init(template)
    with np.load(RUN/"windows.npz", allow_pickle=False) as windows:
        data = {k: windows[k] for k in ("hist", "a_pi", "grad_a", "key")}
    gradients = read(RUN/"gradients.json")["rows"]
    history = read(HISTORY)["stages"]
    if (len(gradients) != 256 or len(history) != 257 or
            any(len(v) != 256 or not np.isfinite(v).all() for v in data.values())):
        raise ValueError("Expected 256 complete and finite historical windows")
    initial = RUN/"ckpt/actor_000000.npz"
    if sha(initial) != history[0]["snapshot_sha256"]:
        raise ValueError("Initial actor drift")
    previous = checkpoint.restore(checkpoint.read(initial)[0], "actor", template)
    state = opt_template
    log, raw, panel = [], [], []
    x = np.broadcast_to(starts(), (4, len(GAPS), 4))
    for i, step in enumerate(gradients):
        u = i + 1
        path = RUN/f"ckpt/full_{u:06d}.npz"
        actual, meta = checkpoint.read(path)
        if (step["update"] != u or meta["update"] != u or history[u]["update"] != u
                or sha(path) != history[u]["snapshot_sha256"]):
            raise ValueError(f"Checkpoint mismatch at {u}")
        recorded = checkpoint.restore(actual, "actor", template)
        # Every argument is shared between the two branches. The optimizer
        # starts from the recorded state again on the next iteration.
        args = (previous, state, data["grad_a"][i], data["hist"][i], data["a_pi"][i, ..., 0],
                np.int32(i), data["key"][i])
        actors = [arrays(previous), arrays(recorded)]
        row = dict(update=u)
        for name, regress in zip(ARMS, functions, strict=True):
            predicted, loss = regress(*args)
            changed = arrays(dict(predicted, obs_norm=recorded["obs_norm"]))
            row[name] = dict(loss=float(loss), step_l2=diff(changed, actors[0])[1])
            actors.append(changed)
        row["error_weight"] = diff(actors[2], actors[1])[0]
        row["error_loss"] = abs(row["control"]["loss"] - step["regression_loss"])
        opening = batch_actor(actors)(x)
        for k in (0, 1):
            expected = [r["opening_raw"] for r in history[i+k]["fresh"]["rows"]]
            np.testing.assert_array_equal(opening[k], expected)
        row["error_opening"] = float(abs(opening[2] - opening[1]).max())
        for name, values in zip(ARMS, opening[2:], strict=True):
            row[name].update(raw_stats(values, opening[0]))
        raw.append(opening)
        log.append(row)
        if u in PANEL:
            panel.append(np.stack([np.concatenate([a.ravel() for a in parts]) for parts in actors[2:]]))
        previous = recorded
        state = checkpoint.restore(actual, "opt_targets", opt_template)
    if not np.isfinite(raw).all() or not np.isfinite(panel).all():
        raise FloatingPointError("Nonfinite replay")
    out.mkdir(parents=True, exist_ok=False)
    bundle = out/"actors.npz"
    np.savez_compressed(bundle, openings=np.stack(raw), panel=np.stack(panel), gaps=GAPS)
    manifest = {str(p): sha(p) for p in (RUN/"windows.npz", RUN/"config.resolved.toml",
                RUN/"policy_spec.json", RUN/"gradients.json", HISTORY, "locks/sources.txt",
                "scripts/critic_updates.py", "reference/h4_dense.py")}
    result = dict(sha256=manifest, actors_sha256=sha(bundle), rates=dict(zip(ARMS, (FULL, LOW))),
                  elapsed_s=time.monotonic()-start, rows=log)
    write(out/"replay.json", result)
    print("Max weight and opening error", max(r["error_weight"] for r in log),
          max(r["error_opening"] for r in log))


def panel_actor(row):
    shapes = ((4,), (4,), (4, 32), (32,), (32, 32), (32,), (32, 1), (1,))
    cuts = np.cumsum([np.prod(shape) for shape in shapes])
    return [x.reshape(shape) for x, shape in zip(np.split(row, cuts[:-1]), shapes, strict=True)]


def verify(out):
    replay = read(out/"replay.json")
    if replay["actors_sha256"] != sha(out/"actors.npz") or any(
            sha(p) != value for p, value in replay["sha256"].items()):
        raise ValueError("Evidence digest mismatch")
    history = read(HISTORY)["stages"]
    with np.load(out/"actors.npz", allow_pickle=False) as z:
        opening, panel = z["openings"], z["panel"]
        np.testing.assert_array_equal(z["gaps"], GAPS)
    if opening.shape != (256, 4, 32) or panel.shape != (len(PANEL), 2, 1257):
        raise ValueError("Wrong actor bundle")
    for i, row in enumerate(replay["rows"]):
        assert row["update"] == i+1
        for j, arm in enumerate(ARMS):
            for k, value in raw_stats(opening[i, j+2], opening[i, 0]).items():
                if row[arm][k] != value:
                    raise ValueError("Opening statistic mismatch")
    for u, params in zip(PANEL, panel, strict=True):
        a, b = map(panel_actor, params)
        np.testing.assert_array_equal(a[:2], b[:2])
        with np.load(RUN/"ckpt"/history[u]["snapshot"], allow_pickle=False) as z:
            for j in (0, 1):
                np.testing.assert_array_equal(a[j], z[f"actor/['obs_norm'][{j}]"])
        for k, actor in enumerate((a, b)):
            np.testing.assert_array_equal(batch_actor([actor])(starts()[None])[0], opening[u-1, k+2])
    return history, opening, panel, replay["rows"]


def score(out):
    start = time.monotonic()
    dest = out/"original.json"
    if dest.exists():
        raise FileExistsError(dest)
    history, opening, panel, _ = verify(out)
    rollout = simulator()
    results = []
    for u, params in zip(PANEL, panel, strict=True):
        rows = rollout(list(map(panel_actor, params)))
        entry = dict(update=u, prior=history[u-1]["fresh"]["successes"],
                     recorded=history[u]["fresh"]["successes"])
        for index, name in enumerate(ARMS):
            np.testing.assert_array_equal([r["opening_raw"] for r in rows[index]], opening[u-1, index+2])
            entry[name] = summarize(rows[index])
        print(u, entry["prior"], entry["recorded"], *(entry[k]["successes"] for k in ARMS), flush=True)
        results.append(entry)
    write(dest, dict(replay_sha256=sha(out/"replay.json"), elapsed_s=time.monotonic()-start, rows=results))


def analyze(out):
    """Pair by historical update and gap. Each set of wins is a separate experiment."""
    history, opening, _, replayed = verify(out)
    result = read(out/"original.json")
    if result["replay_sha256"] != sha(out/"replay.json"):
        raise ValueError("Stale original-runtime scores")

    def sensitivity(sample):
        raw = np.array([[r[arm]["mean_abs"] for arm in ARMS] for r in sample])
        return dict(windows=len(sample), mean_abs=raw.mean(0).tolist(),
                    lower_smaller=int((raw[:, 1] < raw[:, 0]).sum()),
                    max_error={k:max(r["error_"+k] for r in sample) for k in ("weight","opening","loss")})

    def wins(rows):
        return {r["variant"] for r in rows if r["success"]}

    comparison = []
    for u, stage in zip(PANEL, result["rows"], strict=True):
        if u != stage["update"]:
            raise ValueError("Wrong transition index")
        prior = wins(history[u-1]["fresh"]["rows"])
        actual = wins(history[u]["fresh"]["rows"])
        for i, arm in enumerate(ARMS):
            rows = stage[arm]["rows"]
            if stage[arm] != summarize(rows):
                raise ValueError("Mismatched outcome summary")
            np.testing.assert_array_equal([r["gap"] for r in rows], GAPS)
            np.testing.assert_array_equal([r["variant"] for r in rows], np.arange(len(GAPS)))
            np.testing.assert_array_equal([r["opening_raw"] for r in rows], opening[u-1, i+2])
        ctrl, low = (wins(stage[k]["rows"]) for k in ARMS)
        diffs = dict(control_vs_recorded=ctrl ^ actual, only_control=ctrl-low,
                     only_lower=low-ctrl, control_lost=prior-ctrl, lower_lost=prior-low,
                     control_gained=ctrl-prior, lower_gained=low-prior)
        comparison.append(dict(update=u, prior=len(prior), actual=len(actual),
                               control=len(ctrl), lower=len(low),
                               mean_abs=[replayed[u-1][k]["mean_abs"] for k in ARMS],
                               **{k:sorted(v) for k,v in diffs.items()}))
    totals = {k:sum(r[k] for r in comparison) for k in ("prior","actual","control","lower")}
    totals.update({k:sum(len(r[k]) for r in comparison) for k in diffs})
    totals["mean_score"] = [float(np.mean([r[k]["average_score"] for r in result["rows"]]))
                            for k in ARMS]
    report = dict(arm_order=list(ARMS), all=sensitivity(replayed),
                  panel=sensitivity([replayed[u-1] for u in PANEL]), totals=totals,
                  comparisons=comparison, original_sha256=sha(out/"original.json"))
    path = out/"summary.json"
    if path.exists():
        if read(path) != report:
            raise ValueError("Stale intervention report")
    else:
        write(path, report)
    print(report["all"], report["panel"], totals, sep="\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("replay", "score", "verify"))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    {"replay": replay, "score": score, "verify": analyze}[args.phase](args.out)
