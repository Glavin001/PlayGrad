"""Isolated calibration and independent holdout for the existing MuJoCo Level model."""
from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from playgrad.files import read, write
from playgrad.levels import Level, anchor_error, rotate
from playgrad.motion import ACTIONS
from scripts.kinetix_fidelity_cases import (CALIBRATION, CONTROLS, COUNT, FOCUS, LEVELS,
                                            SEED, VARIANTS, holdout)
from scripts.kinetix_matrix_policy import schedules
from scripts.kinetix_matrix_port import batch
from scripts.kinetix_matrix_cases import short

OUT = Path("runs/kinetix-fidelity")
# Preserve the source coefficients, actuator gains and geometry when ranking settings.
ELIGIBLE = ("baseline", "elliptic", "direct", "stiffer_contacts", "elliptic_direct",
            "soft_anchor", "stiff_anchor", "iterations_40")
WINDOW = 32


def local_model(name, variant):
    """A fresh copy for every measurement. Never write XML or change shared defaults."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    level = Level(name)
    m = level.model
    p = level.params
    if variant in ("elliptic", "elliptic_direct"):
        m.opt.cone = mj.mjtCone.mjCONE_ELLIPTIC
    if variant in ("direct", "elliptic_direct"):
        # Compare the normal velocity bias scale beta/dt against a direct reference
        # acceleration beta/dt² and one-step damping. Solvers remain distinct.
        m.pair_solref[:] = [-p["baumgarte_coefficient_collision"]/p["dt"]**2, -1/p["dt"]]
    if variant == "stiffer_contacts":
        m.pair_solimp[:, :2] = .995
    if variant in ("friction_80", "friction_120"):
        m.pair_friction[:, :2] *= .8 if variant.endswith("_80") else 1.2
    if variant in ("soft_anchor", "stiff_anchor"):
        m.eq_solimp[:, :2] = .8 if variant == "soft_anchor" else .995
    if variant == "shallow_wall_margin":
        walls = np.array(level.shape_ids) < 4
        m.pair_margin[walls[m.pair_geom1] | walls[m.pair_geom2]] = -p["slop"]
    if variant == "deep_prism":
        root = ET.fromstring(level.xml)
        for geom in root.iter("geom"):
            if geom.get("type") == "box":
                geom.set("size", " ".join(geom.get("size").split()[:2]+[".75"]))
        level.model = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if variant in ("motor_80", "motor_120"):
        p["base_motor_power"] *= .8 if variant == "motor_80" else 1.2
    if variant == "iterations_40":
        m.opt.iterations = 40
    return level


def audit(name):
    level = Level(name)
    model, p = level.model, level.params
    d = mj.MjData(model)
    d.qpos[:], d.qvel[:] = level.reset()["q"], level.reset()["v"]
    command = np.asarray(ACTIONS["mixed"])
    d.ctrl[:] = level.controls(d.qpos, d.qvel, command)
    mj.mj_forward(model, d)
    mu, mu_error, geometry, walls = [], [], [], []
    for i, (g1, g2) in enumerate(zip(model.pair_geom1, model.pair_geom2, strict=True)):
        f = np.array([level.bodies[level.shape_ids[g]]["friction"] for g in (g1, g2)])
        expected = float(np.linalg.norm(f*p["base_friction"]))
        mu.append(expected)
        mu_error.append(float(abs(model.pair_friction[i, :2]-expected).max()))
    for geom, idx in enumerate(level.shape_ids):
        body = level.bodies[idx]
        center = d.geom_xpos[geom, :2]
        if model.geom_type[geom] == mj.mjtGeom.mjGEOM_BOX:
            src = np.array([body["position"]+rotate(v, body["rotation"]) for v in body["vertices"]])
            offsets = np.array([[-1,-1], [1,-1], [1,1], [-1,1]])*model.geom_size[geom, :2]
            dst = center+offsets@d.geom_xmat[geom].reshape(3, 3)[:2, :2].T
            geometry.append(float(np.linalg.norm(src[:, None]-dst, axis=2).min(axis=1).max()))
            if idx < 4:
                walls.append([dst.min(0).tolist(), dst.max(0).tolist()])
        else:
            geometry.append(float(max(abs(body["radius"]-model.geom_size[geom, 0]),
                                      np.linalg.norm(center-body["position"]))))
    # Check the actuator-to-coordinate mapping before any solver contribution.
    gain_error = float(abs(d.ctrl-d.qfrc_actuator).max())
    moments = {str(b):float(d.qfrc_actuator[3*k+2]) for b, k in level.slots.items()}
    inertia = max(abs(model.body(f"body{b['id']}_2").inertia[2]*b["inverse_inertia"]-1)
                  for b in level.moving)
    motor = [dict(a=j["a_index"], b=j["b_index"], binding=j["motor_binding"],
                  speed=j["motor_speed"], power=j["motor_power"], limited=j["motor_has_joint_limits"])
             for j in level.joints if j["motor_on"] and not j["is_fixed_joint"]]
    contacts = []
    anchors = []
    for tick in range(8*level.fixed["frame_skip"]):
        d.ctrl[:] = level.controls(d.qpos, d.qvel, command)
        mj.mj_step(model, d)
        d.qpos[:], d.qvel[:] = level.clip(d.qpos, d.qvel)
        anchors.append(float(anchor_error(level, d.qpos)))
        for c in d.contact:
            if c.dist <= 0:
                contacts.append(dict(tick=tick+1, ids=[level.shape_ids[g] for g in c.geom],
                                     depth=float(-c.dist), vertical_normal=abs(float(c.frame[2]))))
    assert np.allclose(short(name)[1], command)
    with np.load(Path("runs/kinetix-matrix/native")/(name+".npz"), allow_pickle=False) as ref:
        native = np.flatnonzero(ref["touched"][1])
        body = ref["body"][1][:, list(level.slots)]
    with np.load(Path("runs/kinetix-matrix/cpu")/(name+".npz"), allow_pickle=False) as other:
        candidate = other["body"][1]
    errors = abs(body-candidate)
    omega = errors[..., 5]
    t, slot = np.unravel_index(omega.argmax(), omega.shape)
    mixed = dict(peak_omega_decision=int(t+1), peak_omega_body=list(level.slots)[slot],
                 max_omega_error_by_decision=omega.max(axis=1).tolist(),
                 max_xy_error_by_decision=np.linalg.norm(errors[..., :2], axis=2).max(axis=1).tolist())
    return dict(friction_range=[min(mu), max(mu)], max_friction_error=max(mu_error),
                max_geometry_error=max(geometry), world_wall_bounds=walls,
                max_inertia_error=float(inertia), max_actuator_error=gain_error, initial_torques=moments,
                motors=motor, thrusters=len(level.thrusters), equalities=model.neq, angular_limits=model.ntendon,
                max_anchor_separation=max(anchors), max_penetration=max((c["depth"] for c in contacts), default=0.),
                out_of_plane_normals=sum(c["vertical_normal"] > 1e-6 for c in contacts),
                first_substep=contacts[0] if contacts else None,
                native_first_decision=int(native[0]+1) if len(native) else None, mixed=mixed)


def discrepancy(name, sample, original):
    """Replay the first disagreeing held-out success via public scalar transitions."""
    steps, events, body, _ = sample
    indices = np.flatnonzero((events == 1) != original["success"])
    if not len(indices):
        return None
    i = int(indices[0])
    n = min(steps[i], original["steps"][i])
    level = Level(name)
    state = level.reset()
    reference = original["xy"][i]
    impact = crossing = None
    peak = 0.
    for t, action in enumerate(original["actions"][i, :n]):
        state = level.step(state, action)
        xy = np.array(state["q"]).reshape(-1, 3)[:, :2]
        np.testing.assert_allclose(xy, body[i, t, :, :2], atol=1e-5, rtol=1e-5)
        err = np.linalg.norm(xy-reference[t], axis=1)
        if impact is None and state["contacts"]:
            impact = dict(decision=t+1, pairs=state["contacts"], previous_peak=peak,
                          max_error_at_impact=float(err.max()))
        if crossing is None and err.max() > .01:
            k = int(err.argmax())
            crossing = dict(decision=t+1, body=list(level.slots)[k], source=reference[t, k].tolist(),
                            cpu=xy[k].tolist(), cpu_contacts=state["contacts"])
        peak = max(peak, float(err.max()))
    return dict(index=i, shared_decisions=int(n), first_cpu_contact=impact,
                first_center_error_over_001=crossing, peak_center_error=peak,
                source_success=bool(original["success"][i]), cpu_success=bool(events[i] == 1))


def metrics(cpu, source_xy, source_steps, source_wins, window):
    steps, events, body, _ = cpu
    valid = np.arange(window)[None, :] < np.minimum(steps, source_steps)[:, None]
    diff = body[:, :window, :, :2]-source_xy[:, :window]
    per_step = np.mean(np.sum(diff**2, axis=-1), axis=-1)/50.
    rmse = np.sqrt((per_step*valid).sum(axis=1)/valid.sum(axis=1))
    out = dict(rmse=float(rmse.mean()), paired_samples=len(steps), overlap_decisions=int(valid.sum()))
    if source_wins is not None:
        wins = events == 1
        out.update(successes=int(wins.sum()), reference_successes=int(source_wins.sum()),
                   discordant=int((wins != source_wins).sum()), common_wins=int((wins & source_wins).sum()),
                   success_rate_delta=float(wins.mean()-source_wins.mean()),
                   terminal_time_mae=float(abs(steps-source_steps).mean()))
    return out


def calibrate():
    results, checks = {}, {}
    for name in FOCUS:
        root = Path("runs/kinetix-long/original")/name
        raw = read(root.with_suffix(".json"))
        with np.load(root.with_suffix(".npz"), allow_pickle=False) as reference:
            xy = reference["xy"][CALIBRATION, :WINDOW]
        steps = np.asarray(raw["steps"])[CALIBRATION]
        actions = schedules(name)[CALIBRATION, :WINDOW]
        variants = {}
        for option in VARIANTS:
            level = local_model(name, option)
            sample = batch(level, actions)
            variants[option] = metrics(sample, xy, steps, None, WINDOW)["rmse"]
        results[name] = variants
        checks[name] = audit(name)
        print("Calibrated", name, flush=True)
    mean = {v:float(np.mean([r[v] for r in results.values()])) for v in VARIANTS}
    selected = min(ELIGIBLE, key=mean.get)
    result = dict(selected=selected, calibration=results, averages=mean, eligible=ELIGIBLE, audit=checks)
    # Record the selection before opening any fresh trajectories.
    write(OUT/"selection.json", result)
    return result


def evaluate(selected):
    results = {}
    for name in LEVELS:
        with np.load(OUT/"original"/(name+".npz"), allow_pickle=False) as original:
            commands = holdout(name)
            np.testing.assert_array_equal(commands, original["actions"])
            results[name] = {}
            for label, variant in [("baseline", "baseline"), ("selected", selected)]:
                sample = batch(local_model(name, variant), commands)
                results[name][label] = metrics(sample, original["xy"], original["steps"], original["success"], WINDOW)
                if label == "baseline":
                    results[name][label]["example"] = discrepancy(name, sample, original)
        print("Evaluated", name, flush=True)
    return results


def summarize(results, subset):
    return {key: dict(mean_rmse=float(np.mean([results[n][key]["rmse"] for n in subset])),
                      discordant=sum(results[n][key]["discordant"] for n in subset),
                      total=len(subset)*COUNT, common_wins=sum(results[n][key]["common_wins"] for n in subset),
                      mean_absolute_success_gap=float(np.mean([abs(results[n][key]["success_rate_delta"]) for n in subset])))
            for key in ("baseline", "selected")}


def main():
    result = calibrate()
    rows = evaluate(result["selected"])
    result.update(holdout=rows, calibration_scripts=CALIBRATION, holdout_seed=SEED,
                  windows=WINDOW, focus=summarize(rows, FOCUS), controls=summarize(rows, CONTROLS),
                  metric="Mean per-script body-center RMSE divided by level diagonal, over up to 32 shared steps.",
                  selection="Lowest calibration mean over six focus levels, equal level weights. One setting for all levels.",
                  caveats=["Separate 32-script holdout per level, not the 100-episode signoff.",
                           "Success counts use all 256 decisions or first termination. Missing common wins remain unresolved.",
                           "Only CPU model settings varied. No training, engine substitution or changes to shared models."])
    write("reports/kinetix_fidelity.json", result)
    print(result["selected"], result["focus"], result["controls"])


if __name__ == "__main__":
    main()
