"""Offline compilation of the public forest verification suite, release v1.0.5."""
import hashlib
import json
from pathlib import Path
import runpy
import sys
import time

import jax
import mujoco
import nablaengine
from nablaengine import cuda, fixtures, jax_ffi

CACHE = Path("/cache")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def compile_ffi(name):
    if name == "g1":
        m, pairs, com = jax_ffi._model()
    elif name == "apollo":
        tool = runpy.run_path("scripts/robots/robot_check.py")
        model, meta = tool["load"]("fixtures/robots/apollo/apollo_flat")
        m, pairs, com = jax_ffi._model(model=model, foot_pairs=meta["foot_pairs"], com_body=meta["com_body"])
    else:
        raise ValueError(name)
    plan = jax_ffi.build_plan(m, pairs, "sm_89", com_body=com)
    path, built, key = jax_ffi._build(plan["units"], plan["defines"], "sm_89", jax.ffi.include_dir(),
                                      plan["consts"], plan["unit_arch"] or None)
    return dict(file=Path(path).name, key=key, built=built, sha256=sha(Path(path)))


def compile_binary(name):
    if name == "kernel":
        source = runpy.run_path("scripts/env_check.py")["KERNEL"]
        kwargs = {}
    elif name == "step":
        tool = runpy.run_path("scripts/engine_step_check.py")
        m, mt = fixtures.load_model()
        # engine_step_check.py uses these parser defaults in verify.sh --quick.
        m.opt.iterations = 50
        m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
        m.opt.tolerance = 1e-8
        source, _ = tool["binary_source"](m, mt["foot_pairs"], "forest",
                                          mt.get("torso_body", tool["source"].COM_BODY))
        kwargs = dict(unit="forward")
    else:
        raise ValueError(name)
    path = CACHE/name
    cu = path.with_suffix(".cu")
    cu.write_text(source)
    cuda.compile_cuda(cu, path, **kwargs)
    return dict(file=name, sha256=sha(path), source=sha(cu),
                flags=cuda.compile_command(cu, path, **kwargs)[1:-2])


if __name__ == "__main__":
    assert nablaengine.__version__ == "1.0.5"
    for name in sys.argv[1:]:
        start = time.monotonic()
        print("Compiling", name, flush=True)
        result = (compile_binary if name in ("step", "kernel") else compile_ffi)(name)
        result.update(name=name, seconds=time.monotonic()-start)
        (CACHE/(name+".json")).write_text(json.dumps(result,indent=2)+"\n")
        print(result, flush=True)
