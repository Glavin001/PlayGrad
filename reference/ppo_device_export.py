"""Export the pinned Kinetix entity renderer, PPO network and categorical sampler."""
from pathlib import Path
import sys

import jax
from jax import export
import jax.numpy as jnp
from flax.serialization import msgpack_restore, to_state_dict
from hydra import initialize_config_dir, compose
import numpy as np
from omegaconf import OmegaConf

from kinetix.models import make_network_from_config, GeneralActorCriticRNN
from kinetix.util import generate_params_from_config, load_evaluation_levels, normalise_config
from kinetix.util.train_utils import make_env

from playgrad.files import read, sha, write
from reference.kinetix_tape import EntityPhysics
from scripts.ppo_device_deps import ensure

ROOT = Path("reports/original-ppo")
LEVEL = "s/h4_thrust_aim"
BATCH = 20
CHECKPOINT = "6dce094884ca23f2da8d6ecfe0c7939e2b94601951f3569d265253bd658a7fee"


def prepare():
    weights = ROOT/"model-32.msgpack"
    if sha(weights) != CHECKPOINT:
        raise ValueError("Unexpected PPO weights")
    levels, fixed = load_evaluation_levels([LEVEL])
    base = jax.tree.map(lambda x:x[0], levels)
    with initialize_config_dir(config_dir=str(Path("upstream/Kinetix/configs").resolve()), version_base=None):
        overrides = ["env_size=s", "eval=eval_all", "misc.use_wandb=false"]
        cfg = compose("ppo", overrides=overrides)
    config = normalise_config(OmegaConf.to_container(cfg), "PPO", save_config=False)
    params, _ = generate_params_from_config(config)
    config["static_env_params"] = to_state_dict(fixed)
    env = make_env(config, fixed, params)
    net = make_network_from_config(env, params, config)
    if net.recurrent or params.max_timesteps != 256 or fixed.frame_skip != 2:
        raise ValueError("Wrong h4 model or timing")
    return base, fixed, params, env, net, msgpack_restore(weights.read_bytes())


def build(root):
    ensure(root)
    base, fixed, params, env, net, weights = prepare()
    geometry = EntityPhysics(env.physics_engine, fixed)
    hidden = GeneralActorCriticRNN.initialize_carry(1)
    count = fixed.num_polygons+fixed.num_circles

    def mobile(b):
        return np.flatnonzero(b.active & (b.inverse_mass > 0))

    poly, circle = mobile(base.polygon), mobile(base.circle)
    movers = np.r_[poly, circle+fixed.num_polygons]
    split = len(poly)

    def place(b, idx, q, v):
        return b.replace(position=b.position.at[idx].set(q[:, :2]), rotation=b.rotation.at[idx].set(q[:, 2]),
                         velocity=b.velocity.at[idx].set(v[:, :2]),
                         angular_velocity=b.angular_velocity.at[idx].set(v[:, 2]))

    def single(q, v, mask, key):
        k, a, _ = jax.random.split(key, 3)
        q, v = q.reshape(-1, 3), v.reshape(-1, 3)
        state = base.replace(polygon=place(base.polygon, poly, q[:split], v[:split]),
                             circle=place(base.circle, circle, q[split:], v[split:]))
        obs = env.get_obs(geometry.contacts(state, mask))
        inputs = jax.tree.map(lambda v:v[None, None], (obs, jnp.bool_(False)))
        # Carry float32 dot precision into StableHLO, across JAX runtimes.
        with jax.default_matmul_precision("highest"):
            _, pi, value = net.apply(weights, hidden, inputs)
        return pi.sample(seed=a)[0, 0], k, value.reshape(())

    key = jax.random.split(jax.random.PRNGKey(1), 3)[1]
    keys = jax.vmap(lambda k:jax.random.split(k)[0])(jax.random.split(key, BATCH))
    def first(field):
        return np.concatenate([getattr(shape, field) for shape in (base.polygon, base.circle)])[movers]

    q = np.column_stack((first("position"), first("rotation"))).ravel()
    v = np.column_stack((first("velocity"), first("angular_velocity"))).ravel()
    masks = np.zeros((BATCH, count, count), bool)
    inputs = (np.tile(q, (BATCH, 1)), np.tile(v, (BATCH, 1)), masks, keys)
    sample = jax.jit(jax.vmap(single))
    native = jax.device_get(sample(*inputs))
    artifact = export.export(sample, platforms=("cpu", "cuda"))(*inputs)
    dots = [line for line in artifact.mlir_module().splitlines() if "stablehlo.dot_general" in line]
    if not dots or any("HIGHEST" not in line for line in dots):
        raise ValueError("Exported dot precision is not explicit", [line[:220] for line in dots if "HIGHEST" not in line][:2])
    target = root/"actor.jax"
    target.write_bytes(artifact.serialize())
    np.savez_compressed(root/"reference.npz", keys=keys, first=native[0], next_keys=native[1], value=native[2])
    info = dict(matmul_precision='highest', dots=len(dots), level=LEVEL, batch=BATCH, horizon=params.max_timesteps, dense_reward_scale=params.dense_reward_scale,
                version=jax.__version__, sha256=sha(target), reference=sha(root/"reference.npz"), checkpoint=CHECKPOINT,
                platforms=artifact.platforms, movers=movers.tolist(), shapes=count,
                original=read(ROOT/"evaluation.json")["checkpoints"][-1]["episode_solve_rates"])
    write(root/"actor.json", info)
    print(info, flush=True)


if __name__ == "__main__":
    build(Path(sys.argv[1]))
