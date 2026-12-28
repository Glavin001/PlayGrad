"""Run upstream envs.make through its FFI boundary, then compile offline."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import nablaengine
from nablaengine import envs, jax_ffi
from scripts.official_nabla import ALL_TASKS, BRAX_ASSETS, TASKS, verify_brax_asset
from scripts.precompile import compile_model


class Compiled(Exception):
    """Stop before requesting a device, after retaining the local binary."""


def prepare(name):
    if name not in ALL_TASKS:
        raise ValueError("Unknown benchmark environment")
    if name in BRAX_ASSETS:
        verify_brax_asset(name)
    if nablaengine.__version__ != "1.0.5":
        raise RuntimeError("Use the NablaPO release engine")
    result = {}
    def offline(*, model, foot_pairs):
        if foot_pairs:
            raise ValueError("Unexpected contact override")
        result.update(compile_model(name, model))
        raise Compiled()
    with patch.object(jax_ffi, "init", offline):
        try:
            envs.make(name, backend="jax")
        except Compiled:
            return result
    raise RuntimeError("Unexpected FFI call path")


if __name__ == "__main__":
    for task in sys.argv[1:] or TASKS:
        result = prepare(task)
        Path("/cache", task+".json").write_text(json.dumps(result, indent=2)+"\n")
        print(result, flush=True)
