"""Local transfer boundary checks. No proxy physics is accepted as device evidence."""
import copy
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from playgrad.engine import Engine
from playgrad.files import sha, read, write
from playgrad.levels import Level
from playgrad.transfer import EngineTask, INITIAL_SCENES, SCENES, resolved_transfer
from scripts.bench_plan import package
from scripts.bench_worker import checked_command
from scripts.modal_run import verify, TASKS
from scripts.official_nabla import ROOT, recipe


@pytest.mark.parametrize("task", SCENES)
def test_transfer_no_hidden_overrides(tmp_path, monkeypatch, task):
    assert TASKS["bench-transfer"] == SCENES
    base, protocol = recipe("cheetah-run")
    result, effective = resolved_transfer(task)
    assert effective == protocol
    assert {k for k,v in result.values.items() if base.values[k]!=v} == {"task.env","task.family"}
    key = "b"*20
    lib = tmp_path/f"libdk_g1_sm_89_{key}.so"
    lib.write_bytes(b"\x7fELF\x02\x01"+bytes(12)+b"\x3e\x00")
    write(tmp_path/(task+".json"), dict(name=task, library=lib.name, key=key, version="1.0.5",
          scene=sha(Path("upstream/Kinetix/kinetix/levels")/(task+".json"))))
    plan = package(task, tmp_path, tmp_path, transfer=True, gpu="L40S")
    assert plan["jobs"][0]["projected_usd"] == 0.384552
    altered = copy.deepcopy(plan)
    altered["jobs"][0]["gpu"] = "L4"
    with pytest.raises(ValueError):
        verify(tmp_path/"bundle", altered)
    monkeypatch.chdir(tmp_path/"bundle")
    bad = copy.deepcopy(plan)
    bad["jobs"][0]["check"] = "bench-official"
    with pytest.raises(ValueError):
        verify(Path.cwd(), bad)
    monkeypatch.setenv("PLAYGRAD_CHECK", "bench-transfer")
    args = checked_command(ROOT, tmp_path)
    assert args[1:] == ["-m","scripts.transfer_run",task,str(tmp_path/"bench")]
    record = read("official.json")
    record["values"]["learner.window.cot_clip"] = 3.
    write("official.json", record)
    with pytest.raises(ValueError):
        checked_command(ROOT, tmp_path)


@pytest.mark.parametrize("task", SCENES)
def test_full_engine_interface_shapes(task):
    # Exercise the real adapter with an identity FFI to check JAX structure.
    # No approximate acceleration formula and no reward or motion claim.
    level = Level(task)
    engine = object.__new__(Engine)
    engine.level = level
    engine.model = level.model
    engine.scene = level.scene
    engine.initial = level.reset()
    engine.info = dict(engine="forest", key="stub", built=False, com_words=0)
    engine.products = jnp.zeros(level.model.npair, jnp.int32)
    engine.integrate = lambda q,v,w,u,f,c: (q,v,w,jnp.zeros((len(q),1)))
    engine.decode = lambda data: dict(pair=-jnp.ones_like(data, dtype=jnp.int32),dist=data)
    result, _ = resolved_transfer(task)
    cfg = result.config
    plant = EngineTask(cfg.task)
    plant.__dict__["physics"] = engine
    n = cfg.learner.num_envs
    env = plant.build({"batch_sizes":[n]}).env
    start = env.batch_reset(jax.random.PRNGKey(cfg.run.seed), n)
    def simulate(actions):
        nxt = env.batch_step(start, actions)
        r, _ = env.reward(start,nxt,actions)
        return r.sum(), (env.policy_obs(nxt)[0], env.truncated(nxt), env.restore(env.compact(nxt)))
    u = jnp.zeros((n,6), jnp.float32)
    (_, (obs, done, state)), grad = jax.eval_shape(jax.value_and_grad(simulate, has_aux=True), u)
    assert obs.shape == (n,env.obs_dim) and done.shape == (n,) and grad.shape == u.shape
    assert jax.tree.structure(start) == jax.tree.structure(state)
    assert env.time_limit == level.params["max_timesteps"]
    assert env._clamp is not None


def test_partial_is_never_labeled_final(tmp_path):
    import shutil
    from scripts.transfer_report import report
    sample = Path("reports/official/bridge/learner")
    name = "transfer-example"
    run = tmp_path/"modal"/name/"bench"
    out = tmp_path/"official/results"/name
    shutil.copytree(sample/"cli", run)
    shutil.copytree(sample/"native", out)
    write(out/"partial.json", dict(task=SCENES[0], complete=False))
    result = report(name, tmp_path)
    assert not result["complete"] and result["final"] is None
    assert result["outcomes"] == {"hazard":2}
    assert result["best_observed"]["update"] == 1
    data = read(out/"native-curve.json")
    data["rows"][0]["actor"] = data["rows"][1]["actor"]
    write(out/"native-curve.json", data)
    with pytest.raises(ValueError, match="inconsistent"):
        report(name, tmp_path)


def test_free_disk_only_changes_physics_adapter(monkeypatch):
    from playgrad.transfer import FreeDiskTask, DISK_FAMILY
    from scripts.boundary_compile import xml_hash
    task = SCENES[0]
    base, protocol = resolved_transfer(task)
    corrected, other = resolved_transfer(task,free_disk=True)
    assert other == protocol
    assert corrected.values == {**base.values,"task.family":DISK_FAMILY}
    before = EngineTask.level(task)
    after = FreeDiskTask.level(task)
    assert before.reset() == after.reset() and before.scene == after.scene
    assert before.model.nu == after.model.nu and before.model.nv == after.model.nv
    assert before.model.npair < after.model.npair
    root = Path("reports/modal/h4-boundary-001")
    assert xml_hash(after) == read(root/"free/result.json")["xml"]
    assert xml_hash(before) == read(root/"baseline/result.json")["xml"]
    with pytest.raises((ValueError, RuntimeError)):
        resolved_transfer(SCENES[1],free_disk=True)


def test_paired_worker_requires_verified_contact_model(tmp_path, monkeypatch):
    import json
    from scripts.boundary_compile import build_model, xml_hash
    from scripts.transfer_run import command
    from scripts.official_nabla import CONFIG
    task = SCENES[0]
    cfg, protocol = resolved_transfer(task,free_disk=True)
    spec = dict(task=task, contact_xml=xml_hash(build_model("free")),
                values=json.loads(json.dumps(cfg.values)),protocol=protocol)
    for source in ("locks/inventory.json", f"upstream/Kinetix/kinetix/levels/{task}.json"):
        (tmp_path/source).parent.mkdir(exist_ok=True,parents=True)
        (tmp_path/source).write_bytes(Path(source).read_bytes())
    (tmp_path/"recipe.toml").write_bytes((ROOT/CONFIG).read_bytes())
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PLAYGRAD_CHECK","bench-transfer")
    with pytest.raises((ValueError,RuntimeError), match="physics check mismatch"):
        command(ROOT,tmp_path,spec)
    monkeypatch.setenv("PLAYGRAD_CHECK","boundary-transfer")
    assert command(ROOT,tmp_path,spec)[2] == "scripts.transfer_run"
    with pytest.raises((ValueError,RuntimeError),match="contact model changed"):
        command(ROOT,tmp_path,dict(spec,contact_xml="changed"))


def test_contact_transfer_preserves_learner_and_initial_policy():
    import numpy as np
    from playgrad.transfer import DISK_FAMILY
    from scripts.transfer_run import verify_transfer

    base = Path("reports/modal/transfer-h4-001/bench")
    disk = Path("reports/modal/transfer-h4-disk-001/bench")
    original = read(base/"config.json")["values"]
    assert len(original) == 166
    assert original["task.family"] != DISK_FAMILY
    assert read(disk/"config.json")["values"] == {**original, "task.family": DISK_FAMILY}
    initial = "ckpt/actor_000000.npz"
    with np.load(base/initial) as before, np.load(disk/initial) as after:
        arrays = set(before.files) - {"__meta__"}
        assert len(arrays) == 10 and arrays == set(after.files) - {"__meta__"}
        for key in arrays:
            assert before[key].dtype == after[key].dtype and before[key].shape == after[key].shape
            assert before[key].tobytes() == after[key].tobytes()
    out = Path("reports/official/results/transfer-h4-disk-001")
    audit = verify_transfer("s/h4_thrust_aim", disk, free_disk=True)
    assert audit == read(out/"verified.json")
    replay = read(out/"comparison.json")
    assert replay["contact_xml"] == audit["contact_xml"]
    assert replay["outcomes"] == {"hazard": 1, "goal": 21}
    assert replay["initial"]["outcome"] == "hazard"
    assert replay["final"]["actor_sha256"] == audit["actor_sha256"]
    assert replay["final"]["outcome"] == "goal" and replay["final"]["steps"] == 26


def test_corrected_h4_effective_control_sequences():
    import numpy as np
    out = Path("reports/official/results/transfer-h4-disk-001")
    level = Level("s/h4_thrust_aim")
    thruster, = level.thrusters
    index = level.fixed["num_motor_bindings"] + thruster["thruster_binding"]
    controls = []
    for row in read(out/"comparison.json")["checkpoints"][1:]:
        tape = out/f"{row['update']:06d}"/"native.npz"
        assert row["steps"] == 26
        with np.load(tape) as source:
            controls.append(tuple(np.clip(source["actions"][:,index], 0., 1.)))
    assert len(set(controls)) == 12
    assert controls[-1] == (0., 1., 1., 1.) + (0.,)*22


def test_h4_policy_and_tape_comparison():
    from scripts.h4_hardware import BASE, DISK, CONTROL, MODAL, compare, audit

    unchanged = compare(BASE, BASE)
    assert unchanged["identical_replays"] == unchanged["identical_policies"] == 22
    contact = compare(BASE, DISK)
    assert contact["identical_policies"] == contact["identical_replays"] == 1
    assert contact["different_settings"] == ["task.family"]
    assert contact["changed_events"] == 14
    output = Path("reports/official/contact-parity/hardware.json")
    if (MODAL/CONTROL/"bench/DONE").exists():
        result = audit()
        assert output.exists() and result == read(output)
        assert result["hardware"]["different_settings"] == []
        assert result["contact"]["different_settings"] == ["task.family"]


def test_large_panel_chosen_by_model_cost_and_sensor_layout():
    from playgrad.families import inputs
    catalog = read("reports/families.json")["levels"]
    task = min((name for name in catalog if name.startswith("l/")),
               key=lambda k:(catalog[k]["dofs"], catalog[k]["pairs"], k))
    assert task == INITIAL_SCENES[-1] == "l/h16_thruster_goal"
    layout = read("reports/official/cross-level/layouts.json")[task]
    level = Level(task)
    assert inputs(level)[0] == [4, 5] and layout["observation"] == 679
    assert catalog[task]["dofs"] == level.model.nv == 3
    assert catalog[task]["pairs"] == level.model.npair == 5
    device = read("reports/windows/device.json")["levels"][task]
    assert not device["warnings"]
    for key, record in device["windows"].items():
        if key != "native_score_1":
            assert all(x["numeric_gate"] for x in record["by_binding"].values())
