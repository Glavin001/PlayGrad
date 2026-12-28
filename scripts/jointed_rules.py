"""Same-state motor and contact audit for the archived wheel and arm runs.

The Kinetix interpreter evaluates source rules, without stepping or training.
Incoming poses determine contacts. Outgoing centers determine distance.
"""

import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from playgrad.files import read, sha, write

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "reports/official/jointed-rules"
JOBS = ("wheel", "arm")
MODES = ("original", "full_open", "full_closed")


def oracle(folder, name):
    import jax
    import jax.numpy as jnp
    from jax2d import collision, engine, joint
    from kinetix.environment import env, utils
    from kinetix.environment.spaces import ActionType, ObservationType
    from kinetix.util.saving import load_from_json_file

    with np.load(folder / f"{name}.npz") as data:
        task = str(data["task"])
        ids = data["ids"]
        inputs = [data[k].astype(np.float32) for k in ("q", "v", "u", "after")]
    base, fixed, p = load_from_json_file(task)
    game = env.make_kinetix_env(
        ActionType.CONTINUOUS,
        ObservationType.SYMBOLIC_FLAT,
        None,
        p,
        fixed,
        auto_reset=False,
    )
    physics = game.physics_engine
    n = fixed.num_polygons
    total = n + fixed.num_circles
    pairs = jnp.concatenate(
        [
            physics.poly_poly_pairs,
            physics.circle_poly_pairs + jnp.array([n, 0]),
            physics.circle_circle_pairs + n,
        ]
    )

    @jax.vmap
    def eligible(ij):
        i, j = ij
        a, b = (engine.select_shape(base, k, fixed) for k in (i, j))
        return (
            a.active
            & b.active
            & collision.should_collide(a, b)
            & ((a.inverse_mass != 0) | (b.inverse_mass != 0))
            & base.collision_matrix[i, j]
        )

    def state(q, v):
        def moved(body, offset, rows):
            slots = ids[rows] - offset
            return body.replace(
                position=body.position.at[slots].set(q[rows, :2]),
                rotation=body.rotation.at[slots].set(q[rows, 2]),
                velocity=body.velocity.at[slots].set(v[rows, :2]),
                angular_velocity=body.angular_velocity.at[slots].set(v[rows, 2]),
            )

        return base.replace(
            polygon=moved(base.polygon, 0, np.flatnonzero(ids < n)),
            circle=moved(base.circle, n, np.flatnonzero(ids >= n)),
        )

    @jax.jit
    @jax.vmap
    def one(q, v, u, after):
        src = state(q.reshape(-1, 3), v.reshape(-1, 3))
        dst = state(after.reshape(-1, 3), v.reshape(-1, 3))
        actions = utils.convert_continuous_actions(u, src, fixed, p)

        @jax.vmap
        def drive(link, command):
            a, b = (
                engine.select_shape(src, k, fixed) for k in (link.a_index, link.b_index)
            )
            return joint.apply_motor(a, b, link, command, p)

        da, db = drive(src.joint, actions[: fixed.num_joints])
        delta = (
            jnp.zeros(total).at[src.joint.a_index].add(da).at[src.joint.b_index].add(db)
        )
        rr, cr, cc = physics.calculate_collision_manifolds(src)
        # Jax2D returns only the first polygon manifold slot to Kinetix.
        manifolds = (jax.tree.map(lambda x: x[:, 0], rr), cr, cc)
        event, info = game.compute_reward_info(dst, manifolds)
        raw = jnp.concatenate([m.active for m in manifolds])
        return {
            "bound": actions,
            "delta": delta[ids],
            "raw": raw,
            "event": event,
            "distance": info["distance"],
        }

    batches = []
    for i in range(0, len(inputs[0]), 256):
        rows = np.minimum(np.arange(i, i + 256), len(inputs[0]) - 1)
        batches.append(jax.device_get(one(*(x[rows] for x in inputs))))
    result = jax.tree.map(lambda *xs: np.concatenate(xs)[: len(inputs[0])], *batches)
    np.savez(
        folder / f"{name}-out.npz", pairs=pairs, eligible=eligible(pairs), **result
    )
    active = np.flatnonzero(base.joint.active)
    write(
        folder / f"{name}.json",
        {
            "source": {
                m.__name__: sha(m.__file__)
                for m in (collision, engine, joint, env, utils)
            },
            "motor": {
                attr: np.asarray(getattr(base.joint, attr))[active].tolist()
                for attr in (
                    "a_index",
                    "b_index",
                    "motor_speed",
                    "motor_power",
                    "motor_has_joint_limits",
                    "motor_on",
                )
            },
            "bindings": np.asarray(base.motor_bindings)[active].tolist(),
            "auto": np.asarray(base.motor_auto)[active].tolist(),
            "base_motor_speed": float(p.base_motor_speed),
            "base_motor_power": float(p.base_motor_power),
            "dt": float(p.dt),
            "frame_skip": int(fixed.frame_skip),
        },
    )


def pair_id(a, b):
    return tuple(sorted((int(a), int(b))))


def peak(x):
    return float(np.max(np.abs(x), initial=0))


def collect(folder, name):
    from playgrad.levels import Level
    from scripts import transfer_drift as drift

    job = f"transfer-{name}-001"
    task, _, scores, chosen = drift.rows(job)
    path = drift.DEST / job / "drift.json"
    archive = read(path)
    level = Level(task)
    if (
        level.thrusters
        or level.score_pairs
        or list(level.slots) != archive["moving_ids"]
    ):
        raise ValueError(
            "Expected the archived motor-only scene without extra scoring pairs"
        )
    values = []
    rewards = {k: [] for k in MODES[1:]}
    checks = []
    for check, row in zip(archive["checks"], chosen, strict=True):
        update = row["update"]
        trace = path.parent / f"{update:06d}.npz"
        source = scores / f"{update:06d}/native.npz"
        if (
            sha(trace) != check["trace_sha256"]
            or sha(source) != check["original_sha256"]
            or check["actor"] != row["actor_sha256"]
            or check["update"] != update
        ):
            raise ValueError("Trace provenance mismatch")
        with np.load(trace) as z, np.load(source) as native:
            record = dict(z)
            np.testing.assert_array_equal(record["original_actions"], native["actions"])
            np.testing.assert_array_equal(record["original_rewards"], native["rewards"])
        result = {"update": update, **{m: check[m]["outcome"] for m in MODES}}
        for mode in MODES:
            q, v, u = (record[f"{mode}_{k}"] for k in ("q", "v", "actions"))
            if mode == "original":
                for t, a in enumerate(u):
                    values.append((mode, update, t, 0, q[t], v[t], a, q[t + 1], None))
                continue
            if mode == "full_open":
                np.testing.assert_array_equal(u, record["original_actions"][: len(u)])
                result["first_port_contact_decision"] = check[mode]["first_contact"]
                result["first_applied_difference"] = check["full_closed"][
                    "first_applied_difference"
                ]
                for key in ("q", "v"):
                    original, port = (record[f"{k}_{key}"] for k in ("original", mode))
                    np.testing.assert_array_equal(port[0], original[0])
                    delta = port[1] - original[1]
                    result[f"first_open_{key}_delta"] = delta.tolist()
                    result[f"first_open_{key}_gap"] = peak(delta)
            rewards[mode].extend(record[f"{mode}_rewards"])
            state = level.reset()
            for t, a in enumerate(u):
                substeps = []
                state = level.step(
                    state, a, on_substep=lambda *args, dst=substeps: dst.append(args)
                )
                if t == 0 and mode == "full_open":
                    result["first_port_pairs"] = sorted(
                        {pair_id(*pair) for _, _, hits in substeps for pair in hits}
                    )
                x, w = q[t], v[t]
                for k, (after, speed, contacts) in enumerate(substeps):
                    values.append(
                        (
                            mode,
                            update,
                            t,
                            k,
                            x,
                            w,
                            a,
                            after,
                            {pair_id(*p) for p in contacts},
                        )
                    )
                    x, w = after, speed
                if (
                    not np.array_equal(q[t + 1], x)
                    or not np.array_equal(v[t + 1], w)
                    or state["reward"] != record[f"{mode}_rewards"][t]
                    or len(state["contacts"]) != record[f"{mode}_contacts"][t]
                ):
                    raise ValueError(
                        f"Changed CPU trajectory {task} {update} {mode} {t}"
                    )
        checks.append(result)
    mode, update, tick, sub, q, v, u, after, contacts = zip(*values)
    data = {
        "q": np.asarray(q),
        "v": np.asarray(v),
        "u": np.asarray(u),
        "after": np.asarray(after),
    }
    np.savez(folder / f"{name}.npz", task=task, ids=list(level.slots), **data)
    data.update(
        rewards=rewards,
        mode=np.asarray(mode),
        update=np.asarray(update),
        tick=np.asarray(tick),
        sub=np.asarray(sub),
    )
    print(task, len(values), "samples", flush=True)
    return (
        level,
        data,
        contacts,
        {"job": job, "task": task, "archive": sha(path), "episodes": checks},
    )


def error(x):
    return {"abs_max": peak(x), "abs_p95": float(np.percentile(np.abs(x), 95))}


def differences(left, right, pairs, data, rows):
    # Compare unordered shape-pair incidence, never the number of manifold points.
    changed = left[rows] != right[rows]
    bad = np.flatnonzero(changed.any(axis=1))
    first = None
    if len(bad):
        i = rows[bad[0]]
        first = {k: int(data[k][i]) for k in ("update", "tick", "sub")}
        first["pairs"] = [list(pairs[j]) for j in np.flatnonzero(changed[bad[0]])]
    counts = {}
    for j in np.flatnonzero(changed.any(axis=0)):
        counts[str(pairs[j])] = {
            "only_source": int((changed[:, j] & left[rows, j]).sum()),
            "only_port": int((changed[:, j] & right[rows, j]).sum()),
        }
    return {"rows": len(bad), "first": first, "pairs": counts}


def evaluate(folder, name, payload):
    import jax.numpy as jnp
    import mujoco as mj

    from playgrad.official_bridge import bound_actions
    from playgrad.physics import event

    level, data, contacts, report = payload
    src = read(folder / f"{name}.json")
    with np.load(folder / f"{name}-out.npz") as z:
        rules = dict(z)
    model = level.model
    pairs = [pair_id(*p) for p in rules["pairs"]]
    lookup = {p: j for j, p in enumerate(pairs)}
    eligible = [pairs[j] for j in np.flatnonzero(rules["eligible"])]
    cpu_pairs = [
        pair_id(level.shape_ids[i], level.shape_ids[j])
        for i, j in zip(model.pair_geom1, model.pair_geom2, strict=True)
    ]
    if len(lookup) != len(pairs) or len(set(cpu_pairs)) != len(cpu_pairs):
        raise ValueError("Duplicate pair")
    config = {k: [j[k] for j in level.joints] for k in src["motor"]}
    if (
        src["motor"] != config
        or src["auto"] != [j.get("motor_auto", False) for j in level.joints]
        or src["bindings"] != [j["motor_binding"] for j in level.joints]
        or any(
            src[k] != level.params[k]
            for k in ("base_motor_power", "base_motor_speed", "dt")
        )
        or src["frame_skip"] != level.fixed["frame_skip"]
        or model.opt.timestep != src["dt"]
    ):
        raise ValueError("Conversion differs from native scene")
    np.testing.assert_array_equal(model.actuator_gear[:, 0], np.ones(model.nu))
    np.testing.assert_array_equal(model.actuator_trnid[:, 0], model.dof_jntid)
    inertia = model.body_inertia[model.dof_bodyid[2::3], 2]
    q, v, u = (data[k] for k in ("q", "v", "u"))
    bound = np.asarray(bound_actions(level, jnp.asarray(u)))
    impulse = (
        level.controls(q, v, u.astype(float))[:, 2::3] * model.opt.timestep / inertia
    )
    jax_force = level.controls(
        *(jnp.asarray(x, jnp.float32) for x in (q, v, u)), xp=jnp
    )
    impulse32 = np.asarray(jax_force[:, 2::3] * src["dt"] / jnp.asarray(inertia))
    distance = level.distance(data["after"])
    physical = rules["raw"] & rules["eligible"]
    same = np.zeros_like(physical)
    observed = np.zeros_like(physical)
    cpu_event = np.zeros(len(q), int)
    same_event = np.zeros(len(q), int)
    port = mj.MjData(model)
    for i, (position, speed) in enumerate(
        zip(q.astype(np.float32), v.astype(np.float32), strict=True)
    ):
        port.qpos[:], port.qvel[:] = position, speed
        mj.mj_fwdPosition(model, port)
        hits = {
            pair_id(*(level.shape_ids[g] for g in c.geom))
            for c in port.contact
            if c.dist <= 0
        }
        actual = hits if contacts[i] is None else contacts[i]
        for matrix, group, events in (
            (same, hits, same_event),
            (observed, actual, cpu_event),
        ):
            for pair in group:
                matrix[i, lookup[pair]] = True
            events[i] = event(
                (level.bodies[a]["role"], level.bodies[b]["role"]) for a, b in group
            )
    report.update(
        native=src,
        source_pairs=sorted(eligible),
        port_pairs=sorted(cpu_pairs),
        goal=level.goal_pairs,
        moving_ids=list(level.slots),
        modes={},
    )
    for mode in MODES:
        rows = np.flatnonzero(data["mode"] == mode)
        active = rules["event"][rows]
        report["modes"][mode] = {
            "samples": len(rows),
            "bound_mismatches": int((bound[rows] != rules["bound"][rows]).any(1).sum()),
            "delta_omega": error(impulse[rows] - rules["delta"][rows]),
            "delta_omega_f32": error(impulse32[rows] - rules["delta"][rows]),
            "distance": error(distance[rows] - rules["distance"][rows]),
            "filtered_overlaps": int((rules["raw"][rows] & ~rules["eligible"]).sum()),
            "same_input_pair_difference": differences(
                physical, same, pairs, data, rows
            ),
            "port_precision_pair_difference": differences(
                physical, observed, pairs, data, rows
            ),
            "source_goal_samples": int((active == 1).sum()),
            "source_hazard_samples": int((active == -1).sum()),
            "same_input_event_difference": int((active != same_event[rows]).sum()),
            "port_precision_event_difference": int((active != cpu_event[rows]).sum()),
        }
        if mode != "original":
            # Reconstruct each decision's first hard event or last substep distance.
            groups = rows.reshape(-1, src["frame_skip"])
            events = rules["event"][groups]
            selected = np.where(
                (events != 0).any(1), (events != 0).argmax(1), groups.shape[1] - 1
            )
            final = groups[np.arange(len(groups)), selected]
            step = data["tick"][final] + 1
            d = rules["distance"][final]
            previous = np.where(step == 1, -1, np.roll(d, 1))
            # KinetixEnv.step_env, from source events and distances on the CPU path.
            reward = rules["event"][final] + np.where(
                previous == -1, 0.0, (previous - d) * level.params["dense_reward_scale"]
            )
            cpu_index = np.where(
                (cpu_event[groups] != 0).any(1),
                (cpu_event[groups] != 0).argmax(1),
                groups.shape[1] - 1,
            )
            actual = groups[np.arange(len(groups)), cpu_index]
            report["modes"][mode]["decision_reward"] = error(
                np.asarray(data["rewards"][mode]) - reward
            )
            report["modes"][mode]["decision_event_difference"] = int(
                (cpu_event[actual] != rules["event"][final]).sum()
            )
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--out", type=Path, default=DEST)
    args = parser.parse_args()
    if args.oracle:
        for name in JOBS:
            oracle(args.oracle, name)
        return
    paths = (
        "scripts/jointed_rules.py",
        "playgrad/levels.py",
        "playgrad/official_bridge.py",
        "playgrad/physics.py",
    )
    result = {"sources": {k: sha(ROOT / k) for k in paths}}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        datasets = {name: collect(folder, name) for name in JOBS}
        subprocess.run(
            [
                str(ROOT / ".venv-kinetix/bin/python"),
                "-m",
                "scripts.jointed_rules",
                "--oracle",
                tmp,
            ],
            env={**os.environ, "PYTHONPATH": "/work:/work/upstream/Kinetix"},
            cwd=ROOT,
            timeout=180,
            check=True,
        )
        for name in JOBS:
            result[name] = evaluate(folder, name, datasets[name])
            for mode, data in result[name]["modes"].items():
                print(
                    name,
                    mode,
                    data["delta_omega"],
                    data["same_input_pair_difference"],
                    data["same_input_event_difference"],
                    flush=True,
                )
    write(args.out / "results.json", result)


if __name__ == "__main__":
    main()
