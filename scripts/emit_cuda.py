"""Produce a standalone nvcc compilation check without device discovery."""
import shlex
import shutil
from pathlib import Path

import jax
from nablaengine import jax_ffi
from nablaengine.sensors import raycore
from playgrad.engine import load_case

root = Path("runs/compile")
root.mkdir(exist_ok=True, parents=True)
shutil.copytree(jax.ffi.include_dir(), root/"include", dirs_exist_ok=True)
plan = jax_ffi.build_plan(load_case("fixtures")[0], [], "sm_89")
commands = ["set -eu", "nvcc --version | tee nvcc.txt", "pids=()", "finish_batch() { for p in \"${pids[@]}\"; do wait \"$p\"; done; pids=(); }"]
objects = []
for name, data in sorted(plan["units"].items()):
    (root/name).write_text(data)
    flags = jax_ffi.unit_command(name, "sm_89", plan["defines"], plan["unit_arch"], "include")
    commands.append(shlex.join(["nvcc", *flags, "-c", "-o", name+".o", name]) + " &")
    commands.append('pids+=($!); if (( ${#pids[@]} >= 4 )); then finish_batch; fi')
    objects.append(name+".o")
commands.append("finish_batch")
commands.append(shlex.join(["nvcc", "-shared", "-arch=sm_89", "-o", "h4.so", *objects]))
source = raycore.SOURCE.replace("#include <math.h>\n", "#include <math.h>\n#include <climits>\n")
(root/"rays.cu").write_text(source+raycore.FFI_SOURCE)
commands.extend(["nvcc -O3 -arch=sm_89 -std=c++17 -shared -Xcompiler -fPIC -cudart static -Iinclude -o rays.so rays.cu",
                 "sha256sum h4.so rays.so"])
(root/"compile.sh").write_text("\n".join(commands)+"\n")
