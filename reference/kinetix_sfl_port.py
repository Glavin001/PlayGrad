"""Run public SFL policies against live CPU PlayGrad states.

Use upstream entity features, model, action distribution and evaluation key order.
No Jax2D transitions are executed by the port.
"""
import argparse
import hashlib
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np
import mujoco
from flax.serialization import to_state_dict
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from jax2d.engine import get_pairwise_interaction_indices
from kinetix.models import GeneralActorCriticRNN, make_network_from_config
from kinetix.util import (generate_params_from_config,
                          load_pretrained_checkpoint, normalise_config)
from kinetix.util.train_utils import make_env

from playgrad.files import write
from reference.original import load_evaluation_levels
from scripts.kinetix_sfl_cpu import Attempts, decode
from scripts.kinetix_sfl_fetch import HASHES, checkpoint

ATTEMPTS = 20


def prepare(agent, size):
    params, spec = load_pretrained_checkpoint(checkpoint(agent))
    with initialize_config_dir(config_dir=str(Path("upstream/Kinetix/configs").resolve()), version_base=None):
        config = compose("ppo", overrides=[f"env_size={size}", "eval=eval_all"])
    config = normalise_config(OmegaConf.to_container(config), "PPO", save_config=False)
    config.update(spec["model"])
    if config["legacy_entity_id"] != (agent == "sfl-paper") or config["recurrent_model"]:
        raise ValueError("Unexpected policy configuration")
    names = [name for name in config["eval_levels"] if name.startswith(size+"/")]
    levels, fixed = load_evaluation_levels(names)
    settings, _ = generate_params_from_config(config)
    config["static_env_params"] = to_state_dict(fixed)
    env = make_env(config, fixed, settings)
    network = make_network_from_config(env, settings, config)
    return names, params, env, network, levels, fixed, settings


def body_array(levels):
    def vector(b):
        return np.concatenate([b.position, b.rotation[..., None], b.velocity, b.angular_velocity[..., None]], -1)
    return np.concatenate([vector(levels.polygon), vector(levels.circle)], axis=1)


def render(env, fixed):
    """Populate original renderer inputs using current MuJoCo q, v and physical pairs."""
    _, _, _, cc, cr, rr = get_pairwise_interaction_indices(fixed)
    cc = cc+fixed.num_polygons
    cr = cr.at[:, 0].add(fixed.num_polygons)

    def update(shape, body):
        return shape.replace(position=body[:, :2], rotation=body[:, 2],
                             velocity=body[:, 3:5], angular_velocity=body[:, 5])

    def observation(source, body, mask):
        def contact(manifold, pairs, multiple=False):
            hits = mask[pairs[:, 0], pairs[:, 1]]
            if multiple:
                # The reference renderer ORs the two candidate rectangle contacts.
                hits = jnp.stack([hits, jnp.zeros_like(hits)], axis=-1)
            return manifold.replace(active=hits)

        return env.get_obs(source.replace(
            polygon=update(source.polygon, body[:fixed.num_polygons]),
            circle=update(source.circle, body[fixed.num_polygons:]),
            acc_rr_manifolds=contact(source.acc_rr_manifolds, rr, True),
            acc_cr_manifolds=contact(source.acc_cr_manifolds, cr),
            acc_cc_manifolds=contact(source.acc_cc_manifolds, cc),
        ))
    return jax.vmap(observation)


def action_sampler(env, network, fixed, count):
    observation = render(env, fixed)
    hidden = GeneralActorCriticRNN.initialize_carry(count)

    def sample(params, levels, key, body, mask):
        # Same split sequence as make_eval_fn -> general_eval -> evaluate_rnn.
        key, action_key, _ = jax.random.split(key, 3)
        obs = observation(levels, body, mask)
        x = jax.tree.map(lambda v:v[None], (obs, jnp.zeros(count, dtype=bool)))
        _, pi, _ = network.apply(params, hidden, x)
        action = pi.sample(seed=action_key).squeeze(0)
        return key, action

    return jax.jit(jax.vmap(sample, (None, None, 0, 0, 0)))


def run(agent, size):
    start = time.monotonic()
    names, params, env, network, levels, fixed, settings = prepare(agent, size)
    horizon = settings.max_timesteps
    configs = [Attempts(name, ATTEMPTS, horizon, fixed.num_polygons) for name in names]
    initial = body_array(levels)
    body = np.repeat(initial[None], ATTEMPTS, axis=0)
    mask = np.zeros((*body.shape[:3], body.shape[2]), bool)
    for i, current in enumerate(configs):
        current.place(body[:, i])
    np.testing.assert_allclose(body[0], initial, rtol=1e-6, atol=1e-6)
    expected = jax.vmap(env.get_obs)(levels)
    actual = render(env, fixed)(levels, jnp.asarray(body[0]), jnp.asarray(mask[0]))
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
    print(agent, size, "validated reset on", len(names), "levels", flush=True)

    key = jax.random.split(jax.random.PRNGKey(1), 3)[1]
    keys = jax.vmap(lambda k:jax.random.split(k)[0])(jax.random.split(key, ATTEMPTS))
    sample = action_sampler(env, network, fixed, len(names))
    trace = np.zeros((horizon, ATTEMPTS, len(names), 6), dtype=np.int8)
    for t in range(horizon):
        keys, categories = sample(params, levels, keys, body, mask)
        trace[t] = np.asarray(categories)
        actions = decode(trace[t])
        mask.fill(False)
        for i, current in enumerate(configs):
            current.advance(actions[:, i], mask[:, i])
            current.place(body[:, i])
        if (t+1) % 64 == 0:
            print(agent, size, t+1, "decisions", round(time.monotonic()-start, 1), "s", flush=True)
    results = {}
    for i, (name, current) in enumerate(zip(names, configs, strict=True)):
        if current.first is not None or np.any((current.result == 0) & (current.length != horizon)):
            raise ValueError("Unfinished episode")
        active = np.arange(horizon)[:, None] < current.length
        trace[:, :, i][~active] = -1
        results[name] = dict(wins=int((current.result == 1).sum()), outcome=current.result.tolist(),
                             steps=current.length.tolist(), scalar_check_max_abs=current.max_error,
                             actions_sha256=hashlib.sha256(trace[:, :, i].tobytes()).hexdigest())
    folder = checkpoint(agent)/"manifolds"
    folder.mkdir(exist_ok=True)
    np.save(folder/f"{size}-actions.npy", trace, allow_pickle=False)
    output = folder/f"{size}-cpu.json"
    write(output.with_suffix(".tmp"), dict(levels=results, attempts=ATTEMPTS, version=mujoco.__version__,
                                          jax=jax.__version__, horizon=horizon, checkpoint=agent,
                                          legacy_entity_id=agent == "sfl-paper"))
    output.with_suffix(".tmp").replace(output)
    print(agent, size, sum(r["wins"] for r in results.values())/(len(names)*ATTEMPTS), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("agent", choices=[*HASHES, "both"])
    parser.add_argument("size", choices="sml")
    args = parser.parse_args()
    for name in HASHES if args.agent == "both" else [args.agent]:
        if args.agent != "both" or not (checkpoint(name)/"manifolds"/f"{args.size}-cpu.json").exists():
            run(name, args.size)
