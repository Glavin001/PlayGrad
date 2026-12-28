"""One learner subprocess inside the session deadline."""
from pathlib import Path
import sys
from nablapo.tasks import registry
from nablapo.cli.train import main


def train(env, seed, out):
    if env not in ("gpu-thrust", "gpu-smoke"):
        return main(["configs/small.toml", "--out", out, "--set", f"run.seed={int(seed)}", f"task.env={env}"])
    smoke = env == "gpu-smoke"
    interval = 1 if smoke else 32
    overrides = ["task.family=playgrad_cuda", "task.env=thrust", f"run.updates={interval}",
                 f"run.ckpt_every={interval}", f"run.full_ckpt_every={interval}",
                 "learner.num_envs=32", "learner.window.horizon=4", "learner.window.max_episode_steps=256",
                 "learner.targets.batch=128", "learner.window.remat=true", "learner.window.cot_clip=3.0"]
    main(["configs/small.toml", "--out", out, "--set", f"run.seed={int(seed)}", *overrides])
    if not smoke:
        from nablapo.core import checkpoint
        from playgrad.files import sha, write
        path = Path(out)/"ckpt/full_000032.npz"
        _, meta = checkpoint.read(path)
        if meta["update"] != 32:
            raise ValueError("Missing midpoint learner state")
        write(Path(out)/"resume.json",dict(update=32, checkpoint_sha256=sha(path), final_update=64,
                                           scope="Upstream learner restore inside the same supervised process"))
        main(["--out", out, "--resume", "latest", "--set", "run.updates=64"])


if __name__ == "__main__":
    registry.register("playgrad", "playgrad.nabla:PlayGradTask")
    registry.register("playgrad_cuda", "playgrad.gpu_task:ThrustTask")
    train(*sys.argv[1:])
