import json
import pytest
from scripts.modal_run import reserve, collect, verify, digest, write


def test_bundle(tmp_path):
    root = tmp_path/"bundle"
    root.mkdir()
    (root/"one").write_text("example")
    m = dict(files={"one":digest(root/"one")}, base_revision="a", source_sha256="b")
    write(root/"bundle.json",m)
    job = dict(gpu="L4", engine="control", cpu=4, memory_mib=16384, max_calls=1, max_gpu_seconds=600,
               retries=0, timeout=590, startup_timeout=120, work_cutoff=540,
               publication_cutoff=575, reservation_usd=1., check="integration-smoke")
    plan = dict(**m, jobs=[job],dry_run=True,provider="modal",bundle_sha256=digest(root/"bundle.json"))
    assert verify(root,plan)==job
    for bad in (dict(gpu="A100"),dict(max_calls=2),dict(timeout=591),dict(retries=1)):
        with pytest.raises(ValueError):
            verify(root,dict(plan,jobs=[dict(job,**bad)]))
    with pytest.raises(ValueError,match="bundle mismatch"):
        verify(root,dict(plan,jobs=[dict(job,engine="candidate",check="ppo-replay")]))
    (root/"one").write_text("changed")
    with pytest.raises(ValueError):
        verify(root,plan)


def test_ledger_and_redelivery(tmp_path):
    for bad in (0, 31, float("nan")):
        with pytest.raises(ValueError):
            reserve(tmp_path,"abc",{},bad)
    run = reserve(tmp_path,"abc",{},2)
    with pytest.raises(RuntimeError, match="Unresolved"):
        reserve(tmp_path,"def",{},2)
    files = {"terminal.json":json.dumps(dict(status="completed", elapsed_seconds=10)).encode()}
    collect(run, (files,dict(seconds=11)))
    with pytest.raises(FileExistsError):
        collect(run, (files,dict(seconds=11)))
    with pytest.raises(RuntimeError, match="exhausted"):
        reserve(tmp_path,"def",{},1)
    run = reserve(tmp_path,"def",{},2)
    with pytest.raises(ValueError):
        collect(run,({"../foo.json":b"bad"},dict(seconds=10)))
    with pytest.raises(RuntimeError):
        collect(run,(files,dict(seconds=603)))
    with pytest.raises(RuntimeError, match="deadline"):
        reserve(tmp_path,"ghi",{},3)


def test_only_reuse_identical_bundle_and_engine(tmp_path):
    from scripts.modal_run import cached_image
    plan = dict(bundle_sha256="x",jobs=[dict(engine="control")])
    old = reserve(tmp_path,"old",plan,1)
    write(old/"app.json",dict(image="im-test"))
    assert cached_image(tmp_path,plan) == "im-test"
    assert cached_image(tmp_path,dict(plan,bundle_sha256="y")) is None
    assert cached_image(tmp_path,dict(plan,jobs=[dict(engine="candidate")])) is None


def test_three_parallel_reservations_and_posted_costs(tmp_path):
    def plan(seed):
        return dict(bundle_sha256="verified",jobs=[dict(check="dense-ppo",seed=seed)])
    paths = [reserve(tmp_path,"run-"+str(i),plan(i),3) for i in (92,93,94)]
    with pytest.raises(RuntimeError,match="Duplicate"):
        reserve(tmp_path,"duplicate",plan(92),30)
    with pytest.raises(RuntimeError,match="parallel"):
        reserve(tmp_path,"extra",plan(90),30)
    write(paths[0]/"receipt.json",dict(status="completed"))
    with pytest.raises(RuntimeError,match="exhausted"):
        reserve(tmp_path,"extra",plan(90),3)
    path = reserve(tmp_path,"extra",plan(90),3.10,posted={"run-92":[{"cost_usd":"0.03"}]})
    assert json.loads((path/"reservation.json").read_text())["committed_upper_usd"]==pytest.approx(3.08)


def test_only_disjoint_physics_probes_may_overlap(tmp_path):
    def plan(*levels):
        return dict(jobs=[dict(check="family-probe", levels=levels)])
    first = reserve(tmp_path, "one", plan("l/grasp_easy", "l/grasp_hard"), 3)
    with pytest.raises(RuntimeError, match="Duplicate physics"):
        reserve(tmp_path, "overlap", plan("l/grasp_hard", "m/arm_left"), 3)
    reserve(tmp_path, "two", plan("l/mjc_walker"), 3)
    with pytest.raises(RuntimeError, match="Unresolved"):
        reserve(tmp_path, "train", dict(jobs=[dict(check="family-train")]), 3)
    reserve(tmp_path, "three", plan("m/arm_left"), 3)
    with pytest.raises(RuntimeError, match="parallel"):
        reserve(tmp_path, "four", plan("m/arm_right"), 4)
    write(first/"receipt.json", dict(status="completed"))
    with pytest.raises(RuntimeError, match="Duplicate physics"):
        reserve(tmp_path, "again", plan("l/grasp_easy"), 4)
    with pytest.raises(RuntimeError, match="exhausted"):
        reserve(tmp_path, "four", plan("m/arm_right"), 3)
    reserve(tmp_path, "four", plan("m/arm_right"), 4)


def test_derivative_jobs_share_capacity_but_never_overlap_levels(tmp_path):
    def plan(*names, check="family-windows"):
        return dict(jobs=[dict(check=check, levels=names)])
    first = reserve(tmp_path, "first", plan("l/grasp_easy", "l/grasp_hard"), 3)
    reserve(tmp_path, "second", plan("m/arm_left"), 3)
    with pytest.raises(RuntimeError, match="Duplicate"):
        reserve(tmp_path, "repeat", plan("l/grasp_hard", "m/arm_right"), 3)
    with pytest.raises(RuntimeError, match="Unresolved"):
        reserve(tmp_path, "other-kind", plan("l/gears",check="family-probe"), 3)
    write(first/"receipt.json", dict(status="completed"))
    with pytest.raises(RuntimeError, match="Duplicate"):
        reserve(tmp_path, "overlap", plan("l/grasp_easy"), 3)
    with pytest.raises(RuntimeError, match="exhausted"):
        reserve(tmp_path, "third", plan("l/mjc_walker"), 2)


def test_partial_result_recovery_preserves_existing_bytes(tmp_path):
    run = tmp_path / "saved"
    run.mkdir()
    write(run/"reservation.json", {"plan":{"jobs":[{"check":"joint-profile","gpu":"L40S"}]}})
    files = {"worker.log":b"partial", "coupled/device.json.gz":b"trace",
             "coupled/window.hlo.gz":b"hlo", "terminal.json":b'{"status":"completed","elapsed_seconds":20}'}
    for name in ("coupled/other.gz", "launcher.json", "cache.json", "receipt.json"):
        with pytest.raises(ValueError, match="Unsafe"):
            collect(run, ({**files, name:b"no"},dict(seconds=21)))
        assert not (run/"worker.log").exists()
    (run/"worker.log").write_bytes(b"partial")
    with pytest.raises(FileExistsError):
        collect(run, ({**files,"worker.log":b"wrong"},dict(seconds=21)),recover=True)
    assert not (run/"terminal.json").exists()
    collect(run, (files, dict(seconds=21)),recover=True)
    receipt = json.loads((run/"receipt.json").read_text())
    assert receipt["hashes"] == {k:digest(run/k) for k in files}
    with pytest.raises(FileExistsError):
        collect(run, (files,dict(seconds=21)),recover=True)


def test_separate_native_and_transfer_reservations_require_live_call(tmp_path):
    from scripts.modal_run import reserve
    def plan(check, task):
        return {"jobs": [{"check": check, "task": task}]}
    transfer = plan("bench-transfer", "l/h4_cartpole")
    official = plan("bench-official", "brax-halfcheetah")
    active = reserve(tmp_path, "task-a", transfer, 30)
    with pytest.raises(RuntimeError, match="Unresolved"):
        reserve(tmp_path, "task-b", official, 30)
    (active/"call.json").write_text("{}")
    with pytest.raises(RuntimeError, match="allowance"):
        reserve(tmp_path, "task-b", official, 1)
    second = reserve(tmp_path, "task-b", official, 30)
    assert json.loads((second/"reservation.json").read_text())["concurrent"] == 2
    with pytest.raises(RuntimeError, match="Duplicate"):
        reserve(tmp_path, "task-c", official, 30)


def test_ppo_first_allow_only_declared_models(tmp_path):
    job = {"check":"kinetix-ppo-first", "task":"l/h4_cartpole"}
    run = reserve(tmp_path, "ppo-first", {"jobs":[job]}, 30)
    for path in ("model-2.msgpack", "other/model-0.msgpack", "anything.msgpack"):
        with pytest.raises(ValueError, match="Unsafe"):
            collect(run, ({path:b""}, {}))
    terminal = json.dumps(dict(elapsed_seconds=1, status="completed")).encode()
    files = {"model-0.msgpack":b"x", "model-1.msgpack":b"y", "terminal.json":terminal}
    collect(run, (files, {"seconds":2}))
    assert (run/"model-1.msgpack").read_bytes() == b"y"
