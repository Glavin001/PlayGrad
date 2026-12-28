"""Run exactly the released generic bench CLI and validate the final EMA."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from playgrad.files import read, sha, write
from playgrad.supervisor import run


def checked_command(root, target):
    from scripts.official_nabla import BRAX_ASSETS, argv, recipe, require, verify_brax_asset
    from nablapo.config import resolve

    spec = read("official.json")
    task = spec["task"]
    if os.environ.get("PLAYGRAD_CHECK") in ("bench-transfer", "boundary-transfer", "boundary-control"):
        from scripts.transfer_run import command
        return command(root, target, spec)
    resolved, protocol = recipe(task, root)
    if task in BRAX_ASSETS:
        verify_brax_asset(task)
    require(spec["values"] == json.loads(json.dumps(resolved.values)) and spec["protocol"] == protocol
            and resolve(Path("recipe.toml")).values == resolved.values, "resolved configuration drift")
    cmd = argv(task, target/"bench", root)
    if task in BRAX_ASSETS:
        require(not resolved.config.learner.critic.value_bound, "Brax must not use a reward bound")
        require(cmd[1:3] == ["-m", "nablapo.cli.train"], "unexpected training command")
        cmd[2] = "scripts.brax_train"
    return cmd


def build_arch(spec):
    """The H100 allocation can receive a same-price H200. Both target sm_90."""
    if spec.get("gpu") != "H100":
        return "sm_89"
    from nablaengine import cuda, jax_ffi
    from scripts.official_nabla import require
    require(spec["arch"] == os.environ["DK_ARCH"] == "sm_90"
            and (cuda.device_arch() or jax_ffi._device_arch()) == "sm_90",
            "expected the precompiled Hopper target")
    return "sm_90"


def worker(target):
    import nablaengine
    from scripts.official_nabla import verify_run, require
    spec = read("official.json")
    require(os.environ["PLAYGRAD_CHECK"] in ("bench-official", "bench-transfer", "boundary-transfer", "boundary-control") and os.environ["PLAYGRAD_ENGINE"] == "control"
            and nablaengine.__version__ == "1.0.5", "wrong GPU runtime")
    require(sha(Path(os.environ["DK_CACHE_DIR"])/spec["library"]) == spec["sha256"], "wrong CPU build")
    arch = build_arch(spec)
    root = Path("/work/upstream/NablaPO")
    cmd = checked_command(root, target)
    write(target/"command.json", cmd)
    subprocess.run(cmd, check=True)
    if os.environ["PLAYGRAD_CHECK"] in ("bench-transfer", "boundary-transfer", "boundary-control"):
        from scripts.transfer_run import verify_transfer
        result = verify_transfer(spec["task"], target/"bench", root,
                                 free_disk=os.environ["PLAYGRAD_CHECK"] == "boundary-transfer")
        require(f'libdk_g1_{arch}_{result["engine"]["key"]}.so' == spec["library"], "unverified engine key")
    else:
        result = verify_run(spec["task"], target/"bench", root)
    write(target/"evaluation.json", result)


if __name__ == "__main__":
    out = Path("/outputs") / os.environ["PLAYGRAD_RUN_ID"]
    if out.parent != Path("/outputs") or out.name in ("", ".", ".."):
        raise ValueError("invalid run ID")
    if sys.argv[1:] == ["--child"]:
        worker(out)
    else:
        left = int(float(os.environ["PLAYGRAD_DEADLINE"])-time.monotonic())
        run([sys.executable, __file__, "--child"], out, min(600, left))
