"""Use the pinned source generator. Stop at the NVCC boundary."""
import jax
import pytest
from nablaengine import jax_ffi

from playgrad.families import model_info
from playgrad.files import read
from playgrad.levels import Level
from scripts.families_gpu import prepare_build
from scripts.precompile import ARCH, compile_model


@pytest.mark.parametrize("name", ["s/h2_one_wheel_car", "m/arm_left"])
def test_verified_plan_reused_without_changing_build_inputs(monkeypatch, name):
    level = Level(name)
    expected = read("reports/families.json")["levels"][name]
    assert model_info(level)["library_signature"] == expected["library_signature"]
    plans, builds = [], []
    generate = jax_ffi.build_plan

    def plan(model, feet, arch):
        result = generate(model, feet, arch)
        plans.append(result)
        return result

    def boundary(units, defines, arch, include, constants, flags):
        assert units is plans[-1]["units"] and defines is plans[-1]["defines"]
        assert constants is plans[-1]["consts"]
        assert arch == ARCH and include == jax.ffi.include_dir()
        assert flags == (plans[-1]["unit_arch"] or None)
        builds.append((units, defines, arch, include, constants.tobytes(), flags))
        return "/cache/example.so", True, "offline"

    monkeypatch.setattr(jax_ffi, "build_plan", plan)
    monkeypatch.setattr(jax_ffi, "_build", boundary)
    result = prepare_build(level, expected)
    assert len(plans) == len(builds) == 1
    assert result["name"] == name and result["library"] == "example.so"
    # Original standalone compiler path remains independent.
    compile_model(name, level.model)
    assert len(plans) == len(builds) == 2
    assert builds[0] == builds[1]


def test_rejects_mismatched_input_before_compilation(monkeypatch):
    level = Level("s/h2_one_wheel_car")
    monkeypatch.setattr(jax_ffi, "_build", lambda *args:pytest.fail("Should never reach NVCC"))
    with pytest.raises(ValueError, match="target"):
        prepare_build(level, {"target":{"arch":"sm_90"}})
    with pytest.raises(ValueError, match="generator"):
        prepare_build(level, {"target":{"arch":ARCH}, "library_signature":"stale"})
