"""Check both sides of the released trainer's missing-bound failure on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts.official_nabla import BRAX_ASSETS, argv, require


def check(name):
    import jax
    import nablaengine
    from nablaengine import jax_ffi
    from nablapo.tasks.bench.env import BenchEnv
    from nablapo.cli import train
    from scripts import brax_train

    require(jax.default_backend() == "cpu" and nablaengine.__version__ == "1.0.5", "wrong preflight runtime")
    class PassedBound(Exception):
        pass

    def stop(env):
        require(env.max_reward == 1.0 and env.task.max_reward is None, "wrong compatibility boundary")
        raise PassedBound()

    with TemporaryDirectory() as tmp, patch.object(jax_ffi, "init", return_value={"engine":"forest","version":"1.0.5"}), patch.object(BenchEnv, "tables", stop):
        try:
            train.main(argv(name, Path(tmp) / "unmodified")[3:])
        except TypeError as exc:
            require("'NoneType' and 'float'" in str(exc), "different trainer failure")
        else:
            raise ValueError("Expected upstream missing reward bound")
        try:
            brax_train.main(argv(name, Path(tmp) / "compatibility")[3:])
        except PassedBound:
            print(name, "original failed and compatibility passed after optimizer initialization", flush=True)
            return
        raise ValueError("Expected tables lookup")


if __name__ == "__main__":
    for task in BRAX_ASSETS:
        check(task)
