import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from playgrad.files import read, sha, write
from playgrad.levels import Level
from playgrad.ppo_replay import COUNT, LEVEL, load, pair_mask
from scripts.ppo_device_compare import CPU_TAPE, REFERENCE, compare, trace
from scripts.ppo_device_deps import WHEEL, ensure


def test_contact_ids_padding_duplicates_and_separation():
    level = Level(LEVEL)
    model = level.model
    pair = jnp.int32([[0, 0, 1, -1], [1, -1, -1, -1]])
    distance = jnp.float32([[-.01, .003, .006, -1], [0, -1, -1, -1]])
    result = np.asarray(jax.jit(lambda p,d:pair_mask(level, p, d))(pair, distance))
    assert result.shape == (2, 7, 7)
    for k in range(2):
        a, b = (level.shape_ids[g] for g in (model.pair_geom1[k], model.pair_geom2[k]))
        assert result[k, a, b] and result[k, b, a] and result[k].sum() == 2


def test_export_rejects_invalid_manifest_and_package(tmp_path):
    (tmp_path/"actor.json").write_text("{}")
    with pytest.raises(ValueError, match="manifest mismatch"):
        load(tmp_path, "0"*64, Level(LEVEL))
    (tmp_path/WHEEL).write_text("invalid")
    with pytest.raises(ValueError, match="verification"):
        ensure(tmp_path)


def test_h4_reference_exact_actions_and_lengths():
    record = read(REFERENCE)
    cpu = record["playgrad"]
    data, valid = trace(CPU_TAPE, cpu)
    assert valid.sum() == record["matching_actions"] == record["shared_decisions"]
    assert record["matching_lengths"] == record["matching_wins"] == COUNT
    assert cpu["wins"] == record["original"]["wins"]
    assert cpu["lengths"] == record["original"]["lengths"]
    assert cpu["policy"]["checkpoint"] == sha("reports/original-ppo/model-32.msgpack")
    assert cpu["policy"]["matmul_precision"] == "highest"
    assert cpu["policy"]["dots"] == 116
    assert cpu["policy"]["platforms"] == ["cpu", "cuda"]
    assert data["q"].shape == (256, COUNT, 9)


def test_compare_fixture_requires_hashes_and_counts_only_shared_decisions(tmp_path):
    # A synthetic transport test based on the CPU trace, never published as a GPU run.
    task = tmp_path/"task"
    task.mkdir()
    cpu = read(REFERENCE)["playgrad"]
    write(task/"score.json", dict(cpu, backend="nabla_cuda"))
    shutil.copyfile(CPU_TAPE, task/"rollout.npz")
    hashes = {f"task/{file}":sha(task/file) for file in ("score.json", "rollout.npz")}
    write(tmp_path/"receipt.json", dict(hashes=hashes, status="completed", protocol_violation=False, returncode=0))
    row = compare(task, tmp_path/"no-host")
    assert row["matching_actions"] == row["shared_decisions"] == sum(cpu["lengths"])
    assert row["matching_cpu_events"] == row["matching_success"] == COUNT
    assert row["cpu_state_and_value_error"]["q"]["max_abs"] == 0
    (task/"rollout.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="Unverified"):
        compare(task, tmp_path/"no-host")
