import numpy as np
import pytest

from playgrad.families import REPRESENTATIVES, compare, digest, inputs, unpack
from playgrad.files import read
from playgrad.levels import Level
from scripts.families_pack import build


def test_every_level_and_active_control():
    report = read("reports/families.json")
    original = read("reports/motion.json")
    inventory = read("locks/inventory.json")
    assert set(report["levels"]) == set(inventory["kinetix"])
    assert set(REPRESENTATIVES.values()) <= set(report["levels"])
    assert report["summary"]["packed"] == 74 and report["summary"]["gpu_verified"] == 0
    assert report["summary"]["unique_models"] == 66
    assert report["summary"]["unique_unit_sources"] == 58
    assert report["summary"]["unique_libraries"] == 66
    for name, record in report["levels"].items():
        level = Level(name)
        assert record["xml_sha256"] == digest(level.xml)
        assert record["original_sha256"] == inventory["level_files"][name+".json"]
        assert record["active"] == inputs(level)[0]
        assert record["units"] > 1 and not record["compiled"]
        assert all(abs(p["cpu_slope"]) > 1e-4 for p in record["probes"])
        for command, stats in record["cpu_vs_jax2d"].items():
            assert stats["p95"] == pytest.approx(original["levels"][name][command]["p95"])


def test_portable_roundtrip_and_tamper(tmp_path):
    path = tmp_path/"selected.json"
    build(tmp_path, path, "one-wheel-car")
    directory = tmp_path/REPRESENTATIVES["one-wheel-car"]
    level, case, references, info = unpack(directory)
    assert info["active"] == [0]
    assert case["reset"] == level.reset()
    actual = references["mixed"]["mujoco"]
    assert not any(compare(level, actual, actual)["p95"].values())
    truncated = compare(level, actual[:1], actual)
    assert not truncated["length_match"]
    (directory/"model.xml").write_text("<mujoco/>")
    with pytest.raises(ValueError, match="Package drift"):
        unpack(directory)


def test_jitted_probe_layout_and_terminal_mask():
    import jax
    import jax.numpy as jnp
    from playgrad.engine import batch_reset
    from playgrad.families import PROBE, STEPS
    from scripts.families_gpu import simulate, extract, sensitivity

    # This integrator tests scan, termination and adjoint wiring, not GPU physics.
    class Mock:
        level = Level("m/arm_left")

        def reset(self, n):
            return batch_reset(self.level.reset(), n)

        def step(self, state, commands):
            v = state.v.at[:, 2].set(commands[:, 0]*2.)
            v = v.at[:, 5].set(commands[:, 1]*-3.)
            event = ((state.step == 1) & (commands[:, 0] > .5)).astype(jnp.int32)
            return state._replace(step=state.step+1, q=state.q+v, v=v, event=event)

    case = dict(probes=[dict(binding=0, component=2), dict(binding=1, component=5)], probe=PROBE, h=STEPS)
    sim = Mock()
    rows = sensitivity(sim, case)
    assert all(r["agrees"] and r["disconnected_max"] == 0 for r in rows)
    assert [r["adjoint"] for r in rows] == [2., -3.]
    controls = jnp.array([PROBE, PROBE]).at[1, 0].set(.8)
    states = jax.jit(lambda u: simulate(sim, u, 8))(controls)
    assert len(extract(states, 0)) == 8 and len(extract(states, 1)) == 2
    np.testing.assert_array_equal(states.q[1, 1], states.q[-1, 1])
