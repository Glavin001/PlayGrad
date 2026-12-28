"""Cache model-specific Linux x86-64 libraries on CPU, before attaching an L4."""
import json
import time
from pathlib import Path
import jax
import mujoco
import nablaengine
from nablaengine import engines, jax_ffi

ARCH = "sm_89"


def cheetah():
    from nablaengine import envs
    from nablaengine.envs import convert
    spec = envs.spec("cheetah-run")
    conversion = convert.to_engine(*spec.source(), **spec.convert_options())
    model = conversion.model
    spec.adjust_model(model)
    model.opt.timestep = float(conversion.original.opt.timestep)/spec.refine
    engines.prefer_forest(model)
    return model


def compile_model(name, model):
    start = time.monotonic()
    plan = jax_ffi.build_plan(model, [], ARCH)
    return compile_plan(name, plan, start)


def compile_plan(name, plan, start):
    """Compile the already validated sm_89 inputs without regenerating CUDA."""
    print("Compiling", name, len(plan["units"]), "units", flush=True)
    path, built, key = jax_ffi._build(plan["units"], plan["defines"], ARCH, jax.ffi.include_dir(),
                                      plan["consts"], plan["unit_arch"] or None)
    return dict(name=name, library=Path(path).name, key=key, built=built, seconds=time.monotonic()-start)


if __name__ == "__main__":
    print("NablaEngine", nablaengine.__version__, flush=True)
    compiled = [compile_model("h4", mujoco.MjModel.from_xml_path("fixtures/h4.xml"))]
    if nablaengine.__version__ == "1.0.5":
        compiled.append(compile_model("cheetah", cheetah()))
    else:
        from nablaengine.sensors import raycore
        compiled.append(dict(name="rays", library=Path(raycore.build(ARCH, jax.ffi.include_dir())).name))
    print(json.dumps(compiled), flush=True)
