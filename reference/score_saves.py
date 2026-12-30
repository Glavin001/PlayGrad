"""Has a run learned its level? Plays every saved policy once from the normal start: no noise, no random pushes, no practice starts. CPU, no training.

JAX_PLATFORMS=cpu PYTHONPATH=. .venv/bin/python -m reference.score_saves training RUN...
JAX_PLATFORMS=cpu PYTHONPATH=.:upstream/Kinetix .venv-kinetix/bin/python -m reference.score_saves original RUN...
python -m reference.score_saves table RUN...           one CSV row per run, from the files the other two wrote

`training`: PlayGrad's MuJoCo version of the level. It stands in for NablaEngine, which needs a GPU (how close: "Bug audit of our own code" in
docs/stability-journal.md). `original`: original Kinetix. Writes RUN/wins-training.json and RUN/wins-original.json, one [update, won, decisions] per save.
Policy: NablaPO's running average, PPO's average action. LEARNED: ten saves in a row win and the last ten all win.
RUN is a folder of playgrad.stability.run (arm.json, dense/) or reference.ppo_study (ppo.json, dense/).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

COLUMNS = ("level", "setup", "seed", "decisions_M", "saves", "training_games_won",
           *(f"{p}_{x}" for p in ("training", "original") for x in ("learned", "ten_in_a_row_from_M", "saves_won", "last_ten_won")))


def about(run):
    """(level, setup, seed, decisions per update, record)"""
    if (run / "ppo.json").exists():
        r = json.loads((run / "ppo.json").read_text())
        return r["scene"], "ppo-" + r["simulator"], r["seed"], r["decisions_per_update"], r
    r = json.loads((run / "arm.json").read_text())
    # tries-replay plays 1,280 more decisions per update to fill its memory. arm.json does not count them
    return r["scene"], r["arm"], r["seed"], r["transitions_per_update"] + 1280 * (r["arm"] == "tries-replay"), r


def kinetix_format(run):
    """PPO's own network. False for NablaPO and for `ppo-nabla-demo-matched`, which saves NablaPO's network."""
    with np.load(saves(run)[0]) as z:
        return not any(k.startswith("actor/['net']") for k in z.files)


def saves(run):
    return sorted((run / "dense").glob("*.npz"))


def training(run):
    import jax
    import jax.numpy as jnp

    from playgrad.levels import Level
    from playgrad.observations import initial_contacts, make_observer
    scene = about(run)[0]
    if kinetix_format(run):
        from playgrad.native_ppo_bridge import flax_trace_api
        from reference.ppo_study import native_paths
        jax.devices()
        native_paths()
        from reference.ppo_score import network
        policy, load = network(scene)
        act, scope = (lambda p, o: policy(p, o, jax.random.PRNGKey(0))), flax_trace_api()
    else:
        from contextlib import nullcontext
        scope = nullcontext()

        def load(f):
            with np.load(f) as z:
                n = sum(k.startswith("actor/['net']") for k in z.files) // 2
                return [[z[f"actor/['net'][{i}][{j}]"] for j in range(2)] for i in range(n)], [z[f"actor/['obs_norm'][{i}]"] for i in range(2)]

        def act(p, o):
            net, (mean, var) = p
            x = jnp.clip((o - mean) / jnp.sqrt(var + 1e-8), -10, 10)
            for w, b in net[:-1]:
                x = jax.nn.silu(x @ w + b)
            return x @ net[-1][0] + net[-1][1]
    level = Level(scene)
    see, contacts, rows = make_observer(level, "symbolic_flat"), jnp.asarray(initial_contacts(level)), []
    command = jax.jit(lambda p, q, v: act(p, see(q, v, contacts)))
    with scope:
        for f in saves(run):
            p, s, n = load(f), level.reset(), 0
            while not (s["terminated"] or s["truncated"]):
                s, n = level.step(s, np.clip(np.asarray(command(p, jnp.float32(s["q"]), jnp.float32(s["v"])), float), -1, 1)), n + 1
            rows.append([int(f.stem), int(s["event"] == 1), n])
    return rows


PLAYERS = {}


def original(run, batch=41):
    import jax
    import jax.numpy as jnp
    from kinetix.environment.env import make_kinetix_env
    from kinetix.environment.spaces import ActionType, ObservationType

    from reference.original import load_from_json_file
    scene = about(run)[0]
    kind = scene, kinetix_format(run)
    if kind not in PLAYERS:
        if kind[1]:
            from reference.ppo_score import network
            net, load = network(scene)
            policy = lambda p, o: net(p, o, jax.random.PRNGKey(0))  # noqa: E731
        else:
            from reference.stability_score import act
            from reference.stability_score import load as read
            policy, load = (lambda p, o: act(p, o).reshape(-1)), (lambda f: read(f, "actor"))
        level, fixed, params = load_from_json_file(scene)
        env, key = make_kinetix_env(ActionType.CONTINUOUS, ObservationType.SYMBOLIC_FLAT, None, params, fixed, auto_reset=False), jax.random.PRNGKey(0)

        def play(p):
            def body(c, _):
                state, obs, live, won, n = c
                obs, state, _, done, info = env.step(key, state, policy(p, obs), params)
                return (state, obs, live & ~done, won | (live & done & info["GoalR"]), n + live), None
            return jax.lax.scan(body, (level, env.get_obs(level), True, False, 0), None, params.max_timesteps)[0][3:]
        PLAYERS[kind] = jax.jit(jax.vmap(play)), load
    play, load = PLAYERS[kind]
    files, rows = saves(run), []
    for i in range(0, len(files), batch):
        ps = [load(f) for f in files[i:i + batch]]
        won, n = map(np.asarray, play(jax.tree.map(lambda *x: jnp.stack(x), *ps + [ps[-1]] * (batch - len(ps)))))
        rows += [[int(f.stem), int(won[j]), int(n[j])] for j, f in enumerate(files[i:i + batch])]
    return rows


def verdict(rows, decisions):
    """(learned, millions of decisions at the first of ten wins in a row, saves won, wins among the last ten)"""
    won = [r[1] for r in rows]
    ten = next((i for i in range(len(won) - 9) if all(won[i:i + 10])), None)
    return ten is not None and all(won[-10:]), None if ten is None else round(rows[ten][0] * decisions / 1e6, 2), sum(won), sum(won[-10:])


def row(run):
    level, setup, seed, decisions, record = about(run)
    if (run / "ppo.json").exists():
        games = "" if any(h.get("returned_episode_solved") for h in record["history"]) else 0  # PPO logs a share, not a number
    else:
        f = run / "evidence.jsonl"
        games = sum(int(json.loads(x)["goals"]) for x in f.read_text().splitlines()) if f.exists() else ""
    out = [level, setup, seed, round(record["updates"] * decisions / 1e6, 2), len(saves(run)), games]
    for mode in ("training", "original"):
        f = run / f"wins-{mode}.json"
        learned, ten, won, last = verdict(json.loads(f.read_text()), decisions) if f.exists() else ("", None, "", "")
        out += ["yes" if learned is True else "no" if learned is False else "", "" if ten is None else ten, won, last]
    return out


def main():
    mode, *runs = sys.argv[1:]
    runs = [Path(r) for r in runs]
    if mode == "table":
        w = csv.writer(sys.stdout, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(row(r) for r in runs)
        return
    play = dict(training=training, original=original)[mode]
    for run in runs:
        rows = play(run)
        assert rows, f"no saves in {run}"
        (run / f"wins-{mode}.json").write_text(json.dumps(rows))
        print(run, mode, "learned, ten in a row from (M), saves won, of the last ten:", *verdict(rows, about(run)[3]), "of", len(rows), flush=True)


if __name__ == "__main__":
    main()
