"""Portable Kinetix model packages. Loading requires neither the checkout nor Jax2D."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .files import read, sha, write
from .levels import Level

REPRESENTATIVES = {
    "one-wheel-car": "s/h2_one_wheel_car",
    "arm": "m/arm_left",
    "cartpole": "l/h4_cartpole",
    "gears": "l/gears",
    "chain-lander": "l/chain_lander",
    "hopper": "l/mjc_hopper",
    "pinball": "l/hard_pinball",
}
PROBE = [.25, -.35, .45, -.55, .32, .48]
STEPS = [.01, .003, .001]
PACKAGE_FILES = ("case.json", "model.xml", "reference.json")


def digest(data):
    if isinstance(data, str):
        data = data.encode()
    if not isinstance(data, bytes):
        data = json.dumps(data, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def inputs(level):
    """Structural controls. Instantaneous derivatives can vanish at joint limits."""
    bindings = [[] for _ in range(6)]
    for j in level.joints:
        if (j["is_fixed_joint"] or not j["motor_on"] or j.get("motor_auto") or not j["motor_power"]
                or not j["motor_speed"] or not {j["a_index"], j["b_index"]}.intersection(level.slots)):
            continue
        bindings[j["motor_binding"]].append([j["a_index"], j["b_index"]])
    for t in level.thrusters:
        if t["power"] and t["object_index"] in level.slots:
            bindings[level.fixed["num_motor_bindings"]+t["thruster_binding"]].append([t["object_index"]])
    return [i for i, items in enumerate(bindings) if items], bindings


def model_info(level, arch="sm_89"):
    """Hash actual source and separately baked constants. No CUDA compiler or GPU calls."""
    return model_info_with_plan(level, arch)[0]


def model_info_with_plan(level, arch="sm_89"):
    """Return the same build plan that supplied the source, flags and constants hashes."""
    import nablaengine
    from nablaengine import engines, jax_ffi
    from nablaengine.model.capability import check_forest

    model = level.model
    report = check_forest(model, foot_pairs=[])
    if not report.ok() or engines.name(model) != "forest":
        raise RuntimeError(f"Unsupported {level.level_id}: {report.errors()}")
    plan = jax_ffi.build_plan(model, [], arch)
    source = {name: digest(code) for name, code in plan["units"].items()}
    flags = dict(common=jax_ffi.common_flags(arch), unit_arch=plan["unit_arch"], defines=plan["defines"])
    target = dict(engine=nablaengine.__version__, arch=arch, generator="forest",
                  mujoco=mujoco.__version__, flags_sha256=digest(flags))
    constants = digest(plan["consts"].tobytes())
    library = digest(dict(target=target, source=source, constants=constants))
    # Exclude the display name only. All geometry, inertia, contacts and options remain in the XML.
    dynamics = digest(level.xml.replace(f'model="{level.level_id}"', 'model="kinetix"', 1))
    active, bindings = inputs(level)
    return dict(target=target, units=len(source), source_sha256=digest(source),
                constants_sha256=constants, library_signature=library,
                model_signature=dynamics, xml_sha256=digest(level.xml),
                reset_sha256=digest(level.reset()), scene_sha256=digest(level.scene),
                active=active, bindings=bindings, dynamic_ids=list(level.slots),
                dofs=model.nv, joints=len(level.joints), equalities=model.neq,
                tendons=model.ntendon, pairs=model.npair, geoms=model.ngeom,
                substeps=level.fixed["frame_skip"], iterations=model.opt.iterations,
                warnings=report.codes("warn"), compiled=False, gpu_verified=False), plan


def native_rows(level, native):
    result = []
    for row in native:
        if np.isnan(row).all():
            break
        if not np.isfinite(row).all():
            raise ValueError("Incomplete reference")
        bodies = row[:-2].reshape(-1, 6)[list(level.slots)]
        result.append(dict(q=bodies[:, :3].ravel().tolist(), v=bodies[:, 3:].ravel().tolist(),
                           reward=float(row[-2]), event=int(row[-1])))
    if not result:
        raise ValueError("No reference rows")
    return result


def cpu_rows(level, action, count):
    state, rows = level.reset(), []
    for _ in range(count):
        state = level.step(state, action)
        rows.append({key: state[key] for key in ("q", "v", "reward", "event", "contacts")})
        if state["terminated"] or state["truncated"]:
            break
    return rows


def compare(level, candidate, reference):
    """Same normalization as playgrad.motion, retaining length and event mismatches."""
    residuals, peaks, mismatches, rewards = [], [], [], []
    for i, (a, b) in enumerate(zip(candidate, reference), 1):
        q, v = [(np.asarray(a[key])-b[key]).reshape(-1, 3) for key in ("q", "v")]
        error = np.column_stack((np.linalg.norm(q[:, :2], axis=1)/np.sqrt(50),
                                 abs((q[:, 2]+np.pi) % (2*np.pi)-np.pi)/np.pi,
                                 np.linalg.norm(v[:, :2], axis=1)/level.params["clip_velocity"],
                                 abs(v[:, 2])/level.params["clip_angular_velocity"]))
        residuals.extend(error)
        peaks.append(float(error.max()))
        rewards.append(abs(a["reward"]-b["reward"]))
        if a["event"] != b["event"]:
            mismatches.append(i)
    if not peaks or not np.isfinite(residuals).all() or not np.isfinite(rewards).all():
        raise ValueError("Missing or nonfinite motion")
    p95 = np.percentile(residuals, 95, axis=0)
    return dict(p95=dict(zip(("position", "angle", "velocity", "angular_velocity"), p95.tolist())),
                peak_by_step=peaks, max_reward_error=max(rewards), event_mismatches=mismatches,
                candidate_steps=len(candidate), reference_steps=len(reference),
                length_match=len(candidate) == len(reference))


def probes(level, active):
    """Choose velocity components by CPU-only sensitivity, before seeing any AD result."""
    rows = []
    for idx in active:
        delta = np.eye(6)[idx]*STEPS[1]
        lo, hi = [level.step(level.reset(), np.array(PROBE)+d) for d in (-delta, delta)]
        slope = (np.asarray(hi["v"])-lo["v"])/(2*STEPS[1])
        slot = int(np.argmax(abs(slope)))
        rows.append(dict(binding=idx, component=slot, body=list(level.slots)[slot//3],
                         field=("vx", "vy", "omega")[slot % 3], cpu_slope=float(slope[slot]),
                         cpu_contact_change=lo["contacts"] != hi["contacts"]))
    return rows


def package(directory, level, info, actions, reference):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    case = dict(level=level.level_id, scene=level.scene, reset=level.reset(), actions=actions,
                probe=PROBE, h=STEPS, probes=probes(level, info["active"]))
    write(directory/"case.json", case)
    (directory/"model.xml").write_text(level.xml)
    write(directory/"reference.json", reference)
    manifest = dict(version=1, info=info, files={name: sha(directory/name) for name in PACKAGE_FILES})
    write(directory/"manifest.json", manifest)
    return case


def unpack(directory):
    directory = Path(directory)
    manifest = read(directory/"manifest.json")
    if manifest.get("version") != 1 or set(manifest["files"]) != set(PACKAGE_FILES):
        raise ValueError("Unknown package format")
    for name in PACKAGE_FILES:
        path = directory/name
        if path.is_symlink() or sha(path) != manifest["files"][name]:
            raise ValueError(f"Package drift in {name}")
    case = read(directory/"case.json")
    info = manifest["info"]
    level = Level(case["level"], scene=case["scene"])
    if (level.xml != (directory/"model.xml").read_text() or digest(level.xml) != info["xml_sha256"]
            or level.reset() != case["reset"] or digest(level.scene) != info["scene_sha256"]
            or inputs(level)[0] != info["active"] or list(level.slots) != info["dynamic_ids"]):
        raise ValueError("Model and packaged state disagree")
    return level, case, read(directory/"reference.json"), info
